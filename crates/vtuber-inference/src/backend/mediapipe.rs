//! Worker-owned MediaPipe Face Landmarker VIDEO-mode backend.
//!
//! This module is deliberately independent of Bevy. It verifies and loads the
//! approved task bundle, converts owned camera frames to packed RGB, and
//! decodes one MediaPipe result into the canonical `vtuber-core` contract.

use std::sync::Arc;

use mediapipe::{
    Confidence, Delegate, FaceLandmarker, FaceLandmarkerResult, HandLandmarker,
    HandLandmarkerResult, HandLandmarkerVideo, Image, IouThreshold, ModelSource, PoseLandmarker,
    PoseLandmarkerVideo, Size, Timestamp,
};
use vtuber_core::arm_tracking::PoseArmFrame;
use vtuber_core::{
    CameraFaceTransform, FaceBlendshapeSet, FaceLandmark, FaceTrackingOutcome, FaceTrackingQuality,
    FaceTrackingSample, FrameSeq, MEDIAPIPE_FACE_BLENDSHAPE_COUNT, MEDIAPIPE_FACE_LANDMARK_COUNT,
    MonoTimeNs, VideoFrame,
};

use crate::error::{InferenceError, Result};
use crate::pose_decode::{DecodedPose, decode_hand_result, decode_pose_result};
use crate::runtime::FaceTrackingInference;

use crate::task::{MediaPipeTask, MediaPipeTaskSource};
/// Native Tasks version supplied by the pinned binding.
pub use mediapipe::MEDIAPIPE_VERSION;

/// Identifies the native library selected by the production binding.
pub fn native_library_source() -> Result<&'static str> {
    let library = mediapipe::loader::lib()
        .map_err(|error| InferenceError::MediaPipeLoadFailed(error.to_string()))?;
    Ok(match &library.source {
        mediapipe::loader::LibrarySource::Env(_) => "environment override",
        mediapipe::loader::LibrarySource::Packaged(_) => "packaged library",
        mediapipe::loader::LibrarySource::Cache(_) => "verified cache",
        mediapipe::loader::LibrarySource::Downloaded(_) => "official PyPI wheel download",
    })
}

const MATRIX_AFFINE_EPSILON: f32 = 0.1;

// One 30 Hz capture interval for both models, including conversion.
// Native VIDEO calls cannot be interrupted. A late task retains its own
// model until it finishes, with no queue behind it.
const LANDMARK_BUDGET_NS: u64 = 1_000_000_000 / 30;

/// Independent, ordered VIDEO histories for the pose and hand models.
pub struct MediaPipePoseRuntime {
    pose: LandmarkTask<PoseLandmarkerVideo, DecodedPose>,
    hand: Option<LandmarkTask<HandLandmarkerVideo, HandLandmarkerResult>>,
    pool: rayon_core::ThreadPool,
    person_visible: bool,
    staging: Vec<u8>,
    last_timestamp_ms: Option<i64>,
}

type Timed<T> = (T, [MonoTimeNs; 2]);
type Completion<M, T> = (M, Timed<Option<Result<T>>>);
type LandmarkPair = (Timed<DecodedPose>, Option<Timed<HandLandmarkerResult>>);

fn collect_landmarks(
    visible: &mut bool,
    pose: Result<Option<Timed<DecodedPose>>>,
    hands: Option<impl FnOnce() -> Result<Option<Timed<HandLandmarkerResult>>>>,
    preview: impl FnOnce(&Timed<DecodedPose>) -> Result<()>,
) -> Result<Option<LandmarkPair>> {
    let Some(pose) = pose? else { return Ok(None) };
    let was_visible = *visible;
    *visible = pose.0.observation.is_some();
    let hand = if was_visible && *visible && let Some(finish) = hands {
        preview(&pose)?;
        finish().ok().flatten()
    } else {
        None
    };
    Ok(Some((pose, hand)))
}

struct LandmarkTask<M, T> {
    idle: Option<M>,
    sender: std::sync::mpsc::SyncSender<Completion<M, T>>,
    receiver: std::sync::mpsc::Receiver<Completion<M, T>>,
}

impl<M: Send + 'static, T: Send + 'static> LandmarkTask<M, T> {
    fn new(model: M) -> Self {
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        Self {
            idle: Some(model),
            sender,
            receiver,
        }
    }

    fn start(
        &mut self,
        pool: &rayon_core::ThreadPool,
        deadline: MonoTimeNs,
        infer: impl FnOnce(&mut M) -> Result<T> + Send + 'static,
    ) -> bool {
        // An uncollected result belongs to a past image. Only reclaim the model.
        let Some(mut model) = self
            .idle
            .take()
            .or_else(|| self.receiver.try_recv().ok().map(|v| v.0))
        else {
            return false;
        };
        let sender = self.sender.clone();
        pool.spawn(move || {
            let start = vtuber_core::monotonic_now();
            let result = (start < deadline).then(|| infer(&mut model));
            let _ = sender.send((model, (result, [start, vtuber_core::monotonic_now()])));
        });
        true
    }

    fn finish(&mut self, deadline: MonoTimeNs) -> Result<Option<Timed<T>>> {
        let remaining = deadline.0.saturating_sub(vtuber_core::monotonic_now().0);
        let Ok((model, (result, interval @ [_, end]))) = self
            .receiver
            .recv_timeout(std::time::Duration::from_nanos(remaining))
        else {
            return Ok(None);
        };
        self.idle = Some(model);
        result
            .filter(|_| end <= deadline)
            .transpose()
            .map(|value| value.map(|v| (v, interval)))
    }
}

impl MediaPipePoseRuntime {
    /// Verifies the requested bundles and constructs CPU VIDEO-mode landmarkers.
    ///
    /// Each source may be a path or embedded bytes; the bundle is verified by
    /// SHA-256 before any native object is created.
    pub fn from_task_sources(
        pose: &MediaPipeTaskSource,
        hand: Option<&MediaPipeTaskSource>,
    ) -> Result<Self> {
        let pose = ModelSource::bytes(MediaPipeTask::Pose.read(pose)?);
        let hand = hand
            .map(|source| MediaPipeTask::Hand.read(source))
            .transpose()?;
        let landmarker = PoseLandmarker::builder(pose)
            .delegate(Delegate::Cpu)
            .num_poses(std::num::NonZeroU32::new(1).ok_or_else(|| {
                InferenceError::MediaPipeLoadFailed("one-pose configuration is invalid".into())
            })?)
            .min_pose_detection_confidence(Confidence::HALF)
            .min_pose_presence_confidence(Confidence::HALF)
            .min_tracking_confidence(IouThreshold::HALF)
            .build_for_video()
            .map_err(|error| InferenceError::MediaPipeLoadFailed(error.to_string()))?;
        let hand = hand
            .map(|bytes| {
                HandLandmarker::builder(ModelSource::bytes(bytes))
                    .delegate(Delegate::Cpu)
                    .num_hands(std::num::NonZeroU32::new(2).ok_or_else(|| {
                        InferenceError::MediaPipeLoadFailed(
                            "two-hand configuration is invalid".into(),
                        )
                    })?)
                    .min_hand_detection_confidence(Confidence::HALF)
                    .min_hand_presence_confidence(Confidence::HALF)
                    .min_tracking_confidence(IouThreshold::HALF)
                    .build_for_video()
                    .map(LandmarkTask::new)
                    .map_err(|error| InferenceError::MediaPipeLoadFailed(error.to_string()))
            })
            .transpose()?;

        Ok(Self {
            pose: LandmarkTask::new(landmarker),
            pool: rayon_core::ThreadPoolBuilder::new()
                .num_threads(if hand.is_some() { 2 } else { 1 })
                .thread_name(|i| format!("pose-hand-{i}"))
                .build()
                .map_err(|error| InferenceError::MediaPipeLoadFailed(error.to_string()))?,
            hand,
            person_visible: false,
            staging: Vec::new(),
            last_timestamp_ms: None,
        })
    }

    /// Runs one video inference and returns an owned, engine-neutral arm frame.
    ///
    /// The source sequence and capture time come from the camera frame; the
    /// completion time is retained separately for measurement.
    /// A missed pose deadline retains the previous render input. A successful
    /// no-person detection publishes an explicit loss instead.
    pub fn infer(&mut self, frame: &VideoFrame) -> Result<Option<PoseArmFrame>> {
        self.infer_progressive(frame, |_| Ok(()))
    }

    pub(crate) fn infer_progressive(
        &mut self,
        frame: &VideoFrame,
        publish_pose: impl FnOnce(PoseArmFrame) -> Result<()>,
    ) -> Result<Option<PoseArmFrame>> {
        let started_at = vtuber_core::monotonic_now();
        let deadline = MonoTimeNs(started_at.0.saturating_add(LANDMARK_BUDGET_NS));
        let timestamp_ms = video_timestamp_ms(frame.captured_at, &mut self.last_timestamp_ms)?;
        let image_data = frame.pixels()?.packed_rgb(&mut self.staging)?;
        let timestamp = Timestamp::from_millis(timestamp_ms);
        let size = Size {
            width: frame.width,
            height: frame.height,
        };
        // Each native Image owns a copy. No task borrows the staging buffer.
        let image = || {
            Image::from_rgb(size, image_data)
                .map_err(|error| InferenceError::MediaPipeFrameConversion(error.to_string()))
        };
        let pose_image = image()?;
        if !self.pose.start(&self.pool, deadline, move |model| {
            let result = model
                .detect_for_video(&pose_image, timestamp)
                .map_err(|error| InferenceError::MediaPipeFrameInference(error.to_string()))?;
            decode_pose_result(&result)
                .map_err(|error| InferenceError::MediaPipeOutputContract(error.to_string()))
        }) {
            return Ok(None);
        }
        let finish_hand = if self.person_visible
            && let Some(hand) = self.hand.as_mut()
            && let Ok(hand_image) = image()
            && hand.start(&self.pool, deadline, move |model| {
                model
                    .detect_for_video(&hand_image, timestamp)
                    .map_err(|error| InferenceError::MediaPipeFrameInference(error.to_string()))
            })
        {
            Some(move || hand.finish(deadline))
        } else {
            None
        };
        let trace_for = |pose: &DecodedPose, pose_interval, hand_pending| {
            vtuber_core::arm_tracking::PoseInferenceTrace {
                image_size: [frame.width, frame.height],
                started_at,
                pose_interval,
                hand_pending,
                hand_interval: None,
                detected_hands: None,
                pose_image: pose.image,
                hand_image: [None; 2],
            }
        };
        let Some(((mut decoded, pose_interval), hands)) = collect_landmarks(
            &mut self.person_visible,
            self.pose.finish(deadline),
            finish_hand,
            |(pose, interval)| {
                publish_pose(PoseArmFrame {
                    source_seq: frame.seq,
                    captured_at: frame.captured_at,
                    inference_finished_at: vtuber_core::monotonic_now(),
                    trace: Some(trace_for(pose, *interval, true)),
                    observation: pose.observation,
                })
            },
        )?
        else {
            return Ok(None);
        };
        let mut trace = trace_for(&decoded, pose_interval, false);
        if let Some((hand_result, interval)) = hands {
            trace.hand_interval = Some(interval);
            trace.detected_hands = Some(hand_result.hand_landmarks.len());
            if let Some(observation) = decoded.observation.as_mut()
                && let Ok(hands) = decode_hand_result(&hand_result, &decoded.wrist_xy)
            {
                trace.hand_image = hands.map(|hand| hand.map(|h| h.wrist_image));
                let [left, right] = hands.map(|hand| hand.map(|h| h.world));
                observation.left.hand = left;
                observation.right.hand = right;
            }
        }
        let inference_finished_at = vtuber_core::monotonic_now();
        Ok(Some(PoseArmFrame {
            source_seq: frame.seq,
            captured_at: frame.captured_at,
            inference_finished_at,
            trace: Some(trace),
            observation: decoded.observation,
        }))
    }
}

/// A MediaPipe Face Landmarker runtime owned by one inference worker.
pub struct MediaPipeRuntime {
    landmarker: FaceLandmarker,
    staging: Vec<u8>,
    last_timestamp_ms: Option<i64>,
}

impl MediaPipeRuntime {
    /// Verifies the selected task and builds the worker-owned CPU VIDEO landmarker.
    pub fn from_task_source(task: &MediaPipeTaskSource) -> Result<Self> {
        let source = ModelSource::bytes(MediaPipeTask::Face.read(task)?);
        let landmarker = FaceLandmarker::builder(source)
            .delegate(Delegate::Cpu)
            .num_faces(std::num::NonZeroU32::new(1).ok_or_else(|| {
                InferenceError::MediaPipeLoadFailed("one-face configuration is invalid".into())
            })?)
            .min_face_detection_confidence(Confidence::HALF)
            .min_face_presence_confidence(Confidence::HALF)
            .min_tracking_confidence(IouThreshold::HALF)
            .output_blendshapes(true)
            .output_transformation_matrixes(true)
            .build_for_video()
            .map_err(|error| InferenceError::MediaPipeLoadFailed(error.to_string()))?;

        Ok(Self {
            landmarker,
            staging: Vec::new(),
            last_timestamp_ms: None,
        })
    }
}

impl FaceTrackingInference for MediaPipeRuntime {
    fn infer_face_tracking(&mut self, frame: &VideoFrame) -> Result<FaceTrackingOutcome> {
        let timestamp_ms = video_timestamp_ms(frame.captured_at, &mut self.last_timestamp_ms)?;
        let image_data = frame.pixels()?.packed_rgb(&mut self.staging)?;
        let image = Image::from_rgb(
            Size {
                width: frame.width,
                height: frame.height,
            },
            image_data,
        )
        .map_err(|error| InferenceError::MediaPipeFrameConversion(error.to_string()))?;
        let inference_started_at = vtuber_core::monotonic_now();
        let result = self
            .landmarker
            .detect_for_video(&image, Timestamp::from_millis(timestamp_ms))
            .map_err(|error| InferenceError::MediaPipeFrameInference(error.to_string()))?;
        let inference_finished_at = vtuber_core::monotonic_now();

        decode_result(
            frame.seq,
            frame.captured_at,
            frame.width,
            frame.height,
            inference_started_at,
            inference_finished_at,
            result,
        )
    }
}

#[expect(
    clippy::indexing_slicing,
    reason = "the result is checked above to hold exactly one face, one blendshape set and one matrix before the first-element reads"
)]
fn decode_result(
    source_seq: FrameSeq,
    captured_at: MonoTimeNs,
    image_width: u32,
    image_height: u32,
    inference_started_at: MonoTimeNs,
    inference_finished_at: MonoTimeNs,
    result: FaceLandmarkerResult,
) -> Result<FaceTrackingOutcome> {
    if result.landmarks.is_empty() {
        if !result.blendshapes.is_empty() || !result.transformation_matrixes.is_empty() {
            return Err(contract_error(
                "no-face result contained auxiliary face outputs",
            ));
        }
        return Ok(FaceTrackingOutcome::NoFace {
            source_seq,
            captured_at,
            inference_started_at,
            inference_finished_at,
        });
    }

    if result.landmarks.len() != 1
        || result.blendshapes.len() != 1
        || result.transformation_matrixes.len() != 1
    {
        return Err(contract_error(format!(
            "expected one face, one blendshape set, and one matrix; got faces={}, blendshape_sets={}, matrices={}",
            result.landmarks.len(),
            result.blendshapes.len(),
            result.transformation_matrixes.len()
        )));
    }

    let source_landmarks = &result.landmarks[0];
    if source_landmarks.len() != MEDIAPIPE_FACE_LANDMARK_COUNT {
        return Err(contract_error(format!(
            "expected {MEDIAPIPE_FACE_LANDMARK_COUNT} landmarks, got {}",
            source_landmarks.len()
        )));
    }
    let landmarks: Vec<FaceLandmark> = source_landmarks
        .iter()
        .enumerate()
        .map(|(index, landmark)| {
            let value = FaceLandmark {
                x: landmark.point.x(),
                y: landmark.point.y(),
                z: landmark.point.z(),
                visibility: landmark.visibility.map(|value| value.get()),
                presence: landmark.presence.map(|value| value.get()),
            };
            if value.x.is_finite()
                && value.y.is_finite()
                && value.z.is_finite()
                && value
                    .visibility
                    .is_none_or(|confidence| confidence.is_finite())
                && value
                    .presence
                    .is_none_or(|confidence| confidence.is_finite())
            {
                Ok(value)
            } else {
                Err(contract_error(format!(
                    "landmark {index} contains a non-finite value"
                )))
            }
        })
        .collect::<Result<Vec<_>>>()?;

    let source_blendshapes = &result.blendshapes[0];
    if source_blendshapes.len() != MEDIAPIPE_FACE_BLENDSHAPE_COUNT {
        return Err(contract_error(format!(
            "expected {MEDIAPIPE_FACE_BLENDSHAPE_COUNT} blendshapes, got {}",
            source_blendshapes.len()
        )));
    }
    let pairs: Vec<(&str, f32)> = source_blendshapes
        .iter()
        .map(|category| {
            let name = category.category_name.as_deref().ok_or_else(|| {
                contract_error("blendshape category is missing its official name")
            })?;
            let score = category.score.get();
            if score.is_finite() && (0.0..=1.0).contains(&score) {
                Ok((name, score))
            } else {
                Err(contract_error(format!(
                    "blendshape `{name}` has invalid score {score}"
                )))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let blendshapes =
        FaceBlendshapeSet::from_pairs(&pairs).map_err(|error| contract_error(error.to_string()))?;

    let (camera_to_face, matrix_orthogonality_error, matrix_determinant) =
        matrix_transform(&result)?;
    let face_center = face_center(&landmarks)?;
    let landmark_presence_median = median_presence(&landmarks);
    let sample = FaceTrackingSample::try_new(
        source_seq,
        captured_at,
        inference_started_at,
        inference_finished_at,
        camera_to_face,
        face_center,
        [image_width, image_height],
        Arc::from(landmarks),
        blendshapes,
        FaceTrackingQuality {
            landmark_presence_median,
            matrix_orthogonality_error,
            matrix_determinant,
        },
    )
    .map_err(|error| contract_error(error.to_string()))?;
    Ok(FaceTrackingOutcome::Face(sample))
}

#[expect(
    clippy::indexing_slicing,
    reason = "`.first()` supplies the only matrix and both loops are bounded by the fixed 4x4 transform contract"
)]
fn matrix_transform(result: &FaceLandmarkerResult) -> Result<(CameraFaceTransform, f32, f32)> {
    let matrix = result
        .transformation_matrixes
        .first()
        .ok_or_else(|| contract_error("missing transformation matrix"))?;
    let mut column_major = [0.0; 16];
    for column in 0..4 {
        for row in 0..4 {
            column_major[column * 4 + row] = matrix.get(row, column);
        }
    }
    matrix_from_column_major(column_major)
}

#[expect(
    clippy::indexing_slicing,
    reason = "the fixed 4×4 matrix bounds both row and column indices"
)]
fn matrix_from_column_major(column_major: [f32; 16]) -> Result<(CameraFaceTransform, f32, f32)> {
    let mut values = [[0.0; 4]; 4];
    for (column, column_values) in column_major.as_chunks::<4>().0.iter().enumerate() {
        for (row, value) in column_values.iter().copied().enumerate() {
            values[row][column] = value;
        }
    }
    if !values.iter().flatten().all(|value| value.is_finite()) {
        return Err(contract_error(
            "transformation matrix contains non-finite data",
        ));
    }
    let affine = values[3][0].abs() <= MATRIX_AFFINE_EPSILON
        && values[3][1].abs() <= MATRIX_AFFINE_EPSILON
        && values[3][2].abs() <= MATRIX_AFFINE_EPSILON
        && (values[3][3] - 1.0).abs() <= MATRIX_AFFINE_EPSILON;
    if !affine {
        return Err(contract_error("transformation matrix is not affine"));
    }

    let determinant = determinant3(values);
    let orthogonality_error = orthogonality_error(values);
    if determinant <= 0.0 {
        return Err(contract_error(format!(
            "transformation matrix determinant must be positive, got {determinant}"
        )));
    }
    let orthonormalized = orthonormalize_rotation(values)?;
    let rotation_xyzw = rotation_to_quaternion(orthonormalized)?;
    let transform = CameraFaceTransform {
        rotation_xyzw,
        translation_xyz: [values[0][3], values[1][3], values[2][3]],
    };
    if !transform.is_valid() {
        return Err(contract_error(
            "transformation rotation is not a unit quaternion",
        ));
    }
    Ok((transform, orthogonality_error, determinant))
}

fn orthonormalize_rotation(values: [[f32; 4]; 4]) -> Result<[[f32; 4]; 4]> {
    let x = normalize([values[0][0], values[1][0], values[2][0]])?;
    let y_raw = [values[0][1], values[1][1], values[2][1]];
    let y = normalize(subtract(y_raw, scale(x, dot(x, y_raw))))?;
    let z = cross(x, y);
    let z_raw = [values[0][2], values[1][2], values[2][2]];
    if dot(z, z_raw) <= f32::EPSILON {
        return Err(contract_error(
            "transformation rotation is degenerate or reflected",
        ));
    }
    Ok([
        [x[0], y[0], z[0], 0.0],
        [x[1], y[1], z[1], 0.0],
        [x[2], y[2], z[2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
}

fn dot(left: [f32; 3], right: [f32; 3]) -> f32 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn scale(value: [f32; 3], factor: f32) -> [f32; 3] {
    [value[0] * factor, value[1] * factor, value[2] * factor]
}

fn subtract(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

fn cross(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn normalize(value: [f32; 3]) -> Result<[f32; 3]> {
    let norm = dot(value, value).sqrt();
    if !norm.is_finite() || norm <= f32::EPSILON {
        return Err(contract_error(
            "transformation rotation contains a zero-length axis",
        ));
    }
    Ok([value[0] / norm, value[1] / norm, value[2] / norm])
}

fn rotation_to_quaternion(values: [[f32; 4]; 4]) -> Result<[f32; 4]> {
    let trace = values[0][0] + values[1][1] + values[2][2];
    let mut quaternion = if trace > 0.0 {
        let scale = (trace + 1.0).sqrt() * 2.0;
        [
            (values[2][1] - values[1][2]) / scale,
            (values[0][2] - values[2][0]) / scale,
            (values[1][0] - values[0][1]) / scale,
            0.25 * scale,
        ]
    } else if values[0][0] > values[1][1] && values[0][0] > values[2][2] {
        let scale = (1.0 + values[0][0] - values[1][1] - values[2][2]).sqrt() * 2.0;
        [
            0.25 * scale,
            (values[0][1] + values[1][0]) / scale,
            (values[0][2] + values[2][0]) / scale,
            (values[2][1] - values[1][2]) / scale,
        ]
    } else if values[1][1] > values[2][2] {
        let scale = (1.0 + values[1][1] - values[0][0] - values[2][2]).sqrt() * 2.0;
        [
            (values[0][1] + values[1][0]) / scale,
            0.25 * scale,
            (values[1][2] + values[2][1]) / scale,
            (values[0][2] - values[2][0]) / scale,
        ]
    } else {
        let scale = (1.0 + values[2][2] - values[0][0] - values[1][1]).sqrt() * 2.0;
        [
            (values[0][2] + values[2][0]) / scale,
            (values[1][2] + values[2][1]) / scale,
            0.25 * scale,
            (values[1][0] - values[0][1]) / scale,
        ]
    };
    let norm = quaternion
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    if !norm.is_finite() || norm <= f32::EPSILON {
        return Err(contract_error(
            "transformation rotation cannot be normalized",
        ));
    }
    for value in &mut quaternion {
        *value /= norm;
    }
    Ok(quaternion)
}

fn determinant3(matrix: [[f32; 4]; 4]) -> f32 {
    matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
}

#[expect(
    clippy::indexing_slicing,
    reason = "the argument is a 4x4 array and both loops are bounded by 3, so every index is below 4"
)]
fn orthogonality_error(matrix: [[f32; 4]; 4]) -> f32 {
    let mut error_squared = 0.0;
    for row in 0..3 {
        for column in 0..3 {
            let dot = (0..3)
                .map(|index| matrix[index][row] * matrix[index][column])
                .sum::<f32>();
            let expected = if row == column { 1.0 } else { 0.0 };
            error_squared += (dot - expected).powi(2);
        }
    }
    error_squared.sqrt()
}

fn face_center(landmarks: &[FaceLandmark]) -> Result<[f32; 2]> {
    let (x, y) = landmarks.iter().fold((0.0, 0.0), |(x, y), landmark| {
        (x + landmark.x, y + landmark.y)
    });
    let count = landmarks.len() as f32;
    let center = [x / count, y / count];
    if center.iter().all(|value| value.is_finite()) {
        Ok(center)
    } else {
        Err(contract_error("landmark centre is not finite"))
    }
}

#[expect(
    clippy::indexing_slicing,
    reason = "`median_index` is half the vector length, which is below the length `select_nth_unstable_by` has just partitioned"
)]
fn median_presence(landmarks: &[FaceLandmark]) -> Option<f32> {
    let mut values: Vec<f32> = landmarks
        .iter()
        .filter_map(|landmark| landmark.presence)
        .collect();
    if values.is_empty() {
        return None;
    }
    let median_index = values.len() / 2;
    values.select_nth_unstable_by(median_index, |left, right| {
        left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
    });
    Some(values[median_index])
}

fn video_timestamp_ms(captured_at: MonoTimeNs, last_timestamp_ms: &mut Option<i64>) -> Result<i64> {
    let candidate = i64::try_from(captured_at.0 / 1_000_000)
        .map_err(|_| InferenceError::MediaPipeTimestampOutOfRange)?;
    let timestamp_ms = match *last_timestamp_ms {
        Some(last) => candidate.max(
            last.checked_add(1)
                .ok_or(InferenceError::MediaPipeTimestampOutOfRange)?,
        ),
        None => candidate,
    };
    *last_timestamp_ms = Some(timestamp_ms);
    Ok(timestamp_ms)
}

fn contract_error(message: impl Into<String>) -> InferenceError {
    InferenceError::MediaPipeOutputContract(message.into())
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )] // tests may panic (AGENTS.md)
    use super::{MediaPipeTask, matrix_from_column_major, video_timestamp_ms};
    use std::sync::Arc;
    use vtuber_core::{FrameSeq, MonoTimeNs, PixelFormat, VideoFrame};

    #[test]
    #[ignore = "requires Quint traces"]
    fn quint_pose_hand() {
        use super::{DecodedPose, InferenceError, collect_landmarks};
        use vtuber_core::arm_tracking::{ArmLandmarks, PoseArmObservation, PoseWorldLandmark};
        let point = PoseWorldLandmark {
            meters: [0.0; 3],
            visibility: None,
            presence: None,
        };
        let arm = ArmLandmarks {
            shoulder: point,
            elbow: point,
            wrist: point,
            hand: None,
        };
        crate::quint_replay::traces("pose_hand", |states| {
            let mut visible = false;
            for (i, row) in states.iter().skip(1).enumerate() {
                let event = row["event"].as_str().unwrap();
                let interval = [MonoTimeNs(i as u64); 2];
                let observation = (event == "person").then_some(PoseArmObservation {
                    left: arm,
                    right: arm,
                    hips: None,
                });
                let pose = match event {
                    "error" => Err(InferenceError::MediaPipeTimestampOutOfRange),
                    "late" => Ok(None),
                    _ => Ok(Some((
                        DecodedPose {
                            observation,
                            image: [None; 2],
                            wrist_xy: [None; 2],
                        },
                        interval,
                    ))),
                };
                let previewed = std::cell::Cell::new(false);
                let mut waited = false;
                let hand = row["hand"].as_str().unwrap();
                let finish = (!matches!(hand, "busy" | "disabled")).then_some(|| {
                    waited = true;
                    assert!(previewed.get());
                    match hand {
                        "ready" => Ok(Some((Default::default(), interval))),
                        "error" => Err(InferenceError::MediaPipeTimestampOutOfRange),
                        _ => Ok(None),
                    }
                });
                let result = collect_landmarks(&mut visible, pose, finish, |(pose, _)| {
                    assert!(pose.observation.is_some());
                    previewed.set(true);
                    Ok(())
                });
                assert_eq!(row["previewed"], previewed.get());
                assert_eq!(row["waited"], waited);
                assert_eq!(row["visible"], visible);
                let result = result.ok().flatten();
                assert_eq!(row["published"], result.is_some());
                assert_eq!(row["attached"], result.is_some_and(|(_, h)| h.is_some()));
            }
        });
    }

    #[test]
    fn busy_native_model_never_queues_or_reuses_a_late_result() {
        use super::LandmarkTask;
        let pool = rayon_core::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let mut task = LandmarkTask::new(());
        let later = MonoTimeNs(vtuber_core::monotonic_now().0 + 5_000_000_000);
        assert!(task.start(&pool, later, move |_| {
            rx.recv().unwrap();
            Ok(1)
        }));
        assert!(task.finish(MonoTimeNs(0)).unwrap().is_none());
        assert!(!task.start(&pool, later, |_| Ok(2)));
        tx.send(()).unwrap();
        while !task.start(&pool, later, |_| Ok(3)) {
            assert!(vtuber_core::monotonic_now() < later);
            std::thread::yield_now();
        }
        assert_eq!(task.finish(later).unwrap().unwrap().0, 3);
        assert!(task.start(&pool, later, |_| Ok(4)));
        pool.broadcast(|_| ());
        assert!(task.finish(MonoTimeNs(0)).unwrap().is_none());
    }

    #[test]
    fn embedded_task_bundle_matches_the_pinned_sha256() {
        assert!(
            MediaPipeTask::Face
                .verify(MediaPipeTask::Face.embedded())
                .is_ok()
        );
    }

    #[test]
    fn embedded_pose_task_bundle_matches_the_pinned_sha256() {
        assert!(
            MediaPipeTask::Pose
                .verify(MediaPipeTask::Pose.embedded())
                .is_ok()
        );
    }

    #[test]
    fn embedded_hand_task_bundle_matches_the_pinned_sha256() {
        assert!(
            MediaPipeTask::Hand
                .verify(MediaPipeTask::Hand.embedded())
                .is_ok()
        );
    }

    fn frame(
        format: PixelFormat,
        width: u32,
        height: u32,
        stride_bytes: usize,
        data: &[u8],
    ) -> VideoFrame {
        VideoFrame {
            seq: FrameSeq(1),
            captured_at: MonoTimeNs(1_000_000),
            width,
            height,
            stride_bytes,
            format,
            data: Arc::from(data.to_vec()),
        }
    }

    #[test]
    fn video_timestamps_are_strictly_increasing() {
        let mut last = None;
        assert_eq!(
            video_timestamp_ms(MonoTimeNs(10_000_000), &mut last).unwrap(),
            10
        );
        assert_eq!(
            video_timestamp_ms(MonoTimeNs(10_000_000), &mut last).unwrap(),
            11
        );
        assert_eq!(
            video_timestamp_ms(MonoTimeNs(9_000_000), &mut last).unwrap(),
            12
        );
    }

    #[test]
    fn bgr_and_stride_are_converted_to_packed_rgb() {
        let source = frame(PixelFormat::Bgr8, 2, 1, 8, &[3, 2, 1, 6, 5, 4]);
        let mut staging = Vec::new();
        assert_eq!(
            source
                .pixels()
                .and_then(|pixels| pixels.packed_rgb(&mut staging))
                .unwrap(),
            &[1, 2, 3, 4, 5, 6]
        );
    }

    #[test]
    fn undersized_stride_is_rejected() {
        let source = frame(PixelFormat::Rgb8, 2, 1, 5, &[0; 5]);
        let mut staging = Vec::new();
        assert!(
            source
                .pixels()
                .and_then(|pixels| pixels.packed_rgb(&mut staging))
                .is_err()
        );
    }

    #[test]
    fn column_major_identity_and_translation_are_decoded_without_transpose() {
        let mut matrix = [0.0; 16];
        matrix[0] = 1.0;
        matrix[5] = 1.0;
        matrix[10] = 1.0;
        matrix[15] = 1.0;
        matrix[12] = 1.0;
        matrix[13] = 2.0;
        matrix[14] = 3.0;
        let (transform, error, determinant) =
            matrix_from_column_major(matrix).expect("affine identity should decode");
        assert_eq!(transform.rotation_xyzw, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(transform.translation_xyz, [1.0, 2.0, 3.0]);
        assert_eq!(error, 0.0);
        assert_eq!(determinant, 1.0);
    }

    #[test]
    fn known_yaw_matrix_extracts_a_proper_rotation() {
        let mut matrix = [0.0; 16];
        matrix[5] = 1.0;
        matrix[2] = -1.0;
        matrix[8] = 1.0;
        matrix[15] = 1.0;
        let (transform, _, determinant) =
            matrix_from_column_major(matrix).expect("known rotation should decode");
        assert!((transform.rotation_xyzw[1] - 2.0_f32.sqrt() / 2.0).abs() < 1.0e-5);
        assert!((transform.rotation_xyzw[3] - 2.0_f32.sqrt() / 2.0).abs() < 1.0e-5);
        assert!((determinant - 1.0).abs() < 1.0e-5);
    }

    #[test]
    fn scaled_rotation_is_orthonormalized_before_quaternion_extraction() {
        let mut matrix = [0.0; 16];
        matrix[0] = 2.0;
        matrix[5] = 2.0;
        matrix[10] = 2.0;
        matrix[15] = 1.0;
        let (transform, error, determinant) =
            matrix_from_column_major(matrix).expect("positive scaled rotation should decode");
        assert_eq!(transform.rotation_xyzw, [0.0, 0.0, 0.0, 1.0]);
        assert!(error > 0.0);
        assert!((determinant - 8.0).abs() < 1.0e-5);
    }

    #[test]
    fn reflection_matrix_is_rejected() {
        let mut matrix = [0.0; 16];
        matrix[0] = -1.0;
        matrix[5] = 1.0;
        matrix[10] = 1.0;
        matrix[15] = 1.0;
        assert!(matrix_from_column_major(matrix).is_err());
    }
}
