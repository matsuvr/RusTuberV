# Third-party notices

## Bundled UI fonts

The UI embeds the same OTF files on Windows and macOS, without loading system
fonts. Japanese and English prefer LINE Seed JP, Korean prefers LINE Seed KR,
and Chinese prefers Noto Sans CJK SC. All three remain available for mixed text.

- `assets/fonts/LINESeedJP_A_OTF_Rg.otf` and `assets/fonts/LINESeedKR-Rg.otf`:
  © LY Corporation. [LINE Seed](https://seed.line.me/) is licensed under
  SIL OFL 1.1; see `assets/fonts/LICENSE-LINESeed.txt`.
- `assets/fonts/NotoSansCJKsc-VF.otf`: © 2014-2021 Adobe
  (http://www.adobe.com/), with Reserved Font Name 'Source'.
  [Noto Sans CJK](https://github.com/notofonts/noto-cjk/tree/main/Sans) is
  licensed under SIL OFL 1.1; see `assets/fonts/LICENSE-NotoSansCJK.txt`.

The license texts are also embedded in the application's OSS licenses view.

## UmebocDC hand poses (converted data)

`crates/vtuber-tracking/src/hand_poses/catalog.rs` includes 20 adapted poses
derived from UmebocDC's `UmebocDC_Hand.211010` (2021-10-10). The user-supplied
archive's `Memo.txt` identifies the distribution, including its animation clips,
as CC0. See [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

Only converted hand-local joint angles are included. The original Unity package,
animation clips, models, and textures are not redistributed.

## bevy_vrm1 (temporary Bevy 0.20 runtime port)

The VRM runtime is based on [not-elm/bevy_vrm1](https://github.com/not-elm/bevy_vrm1)
tag `v0.10.0` (commit `671b71fca7c24f905f71d1be7698a350da262f0e`),
licensed under MIT OR Apache-2.0. The source-only copy in `vendor/bevy_vrm1` uses
[matsuvr/bevy_vrm1](https://github.com/matsuvr/bevy_vrm1) commit
`96678a0c761c2839ccbf6a0d9a92421339fdbafc`, which ports the runtime to
Bevy 0.20: WESL modules, vertex decompression and morph descriptor indexing,
outline depth-stencil views, and lifecycle observer syntax.
The transparency discard fix (upstream PR #68) and final expression weights
(upstream PR #70) are already included in v0.10.0.
A local expression patch ignores overrides of the expression's own procedural group.
See `vendor/bevy_vrm1/NOTICE` and the bundled MIT / Apache-2.0 licenses.

The VRM 0.x import-time normalization, the direct-pose / direct-gaze input
components and writers, and the expression bind-status records in
`crates/vtuber-avatar` are application code owned by this repository (MIT),
ported from the retired `vendor/bevy_vrm1` patch so the upstream runtime's
other behavior can stay untouched. They carry no separate upstream license beyond
the MIT terms of this application.

## NDI® runtime

This application uses the NDI Standard SDK runtime for
transparent avatar output. The runtime library is not included in the normal
source tree and must only be staged from the exact SDK package used for a
release, after its license agreement and SDK documentation have been checked.
An SDK-free build remains available via `--no-default-features`.

NDI® is a registered trademark of Vizrt NDI AB. See the official
[NDI developer site](https://ndi.video/) and the
[NDI SDK documentation](https://docs.ndi.video/all/developing-with-ndi/sdk).

The NDI runtime is a separate proprietary component and is not covered by the
MIT terms of this application. A release that bundles it must
include the exact SDK license/notice material required by that SDK package.
The Windows MSIX includes `Processing.NDI.Lib.Licenses.txt` from the SDK's
`Bin\x64` directory. The Mac app includes `licenses/libndi_licenses.txt` from
`lib/macOS`. Both packages include the SDK license agreement and RUNTIME-TERMS.txt.

This project does not redistribute NDI Tools, NDI Advanced/HX components,
audio codecs, SDK headers, import libraries, or build artifacts. The runtime
is loaded application-locally; the package process does not install anything
into a system directory or edit PATH.

## LLVM libunwind and MinGW-w64 CRT (Windows MSIX)

CLANG64 Windows MSIX packages include MSYS2's unmodified `libunwind.dll` and
its license at `licenses/LLVM-libunwind-LICENSE.txt`. The executable also links
MinGW-w64 CRT code; its notices are included under `licenses/MinGW-w64-CRT/`.
These components retain their own licenses. Windows system libraries are
provided by the operating system and are not bundled.

## grafton-ndi

The Rust sender boundary uses
[grafton-ndi v1.0.0](https://github.com/GrantSparks/grafton-ndi), licensed
under Apache-2.0. Its source and license are obtained through Cargo; the NDI
SDK runtime remains a separately governed distribution component.

## winit (macOS window blur)

`vendor/winit` contains the library sources of [winit 0.30.13](https://github.com/rust-windowing/winit/tree/v0.30.13)
under Apache-2.0. RusTuberV uses AppKit's NSVisualEffectView behind the
Metal view on macOS. The original license is included.

## bevy_window (monitor disconnect lifetime)

`vendor/bevy_window` contains the local bevy_window port to Bevy 0.20.0,
licensed under MIT OR Apache-2.0. Both license texts are retained. Its
monitor-to-window relationship does not despawn windows when a display
disconnects or sleeps; see `vendor/bevy_window/PATCHES.md` for the upstream
source provenance, retained differences and existing regression test.

## nokhwa (bounded macOS frame reads)

`vendor/nokhwa` contains nokhwa 0.10.11 from crates.io, licensed under
Apache-2.0. Its `LICENSE` is retained. The AVFoundation frame reads have a
two-second receive timeout so an interrupted camera can be stopped and
reopened after system sleep; see `vendor/nokhwa/PATCHES.md`.

`vendor/nokhwa-bindings-windows` contains nokhwa-bindings-windows 0.4.6 from
crates.io (Apache-2.0), with local fixes for COM/Media Foundation initialization,
camera identity during hot-plugging, and native resource release. The license
text and provenance are included; see its `PATCHES.md` for changes and limits.

## mediapipe-rs (vendored)

`vendor/mediapipe-rs` is a copy of
[nikicat/mediapipe-rs](https://github.com/nikicat/mediapipe-rs) at revision
`527037fa0fe1339750140283930bbb9560460e9e`, licensed under Apache-2.0. Its
`LICENSE` and `NOTICE` files are retained in the vendored directory. The copy
adds the MediaPipe Pose Landmarker bindings alongside the existing face tasks;
the upstream face API is unchanged. The Mac application loads the signed
library from `Contents/Frameworks`. The Windows MSIX places it beside the executable.
Both include MediaPipe Tasks 0.10.35 from the SHA-256-verified official PyPI
wheel and its license in `licenses/MediaPipe-LICENSE.txt`. Runtime downloads
are disabled in this workspace.

## MyoHub MyoArm anatomical parameters

The CMC, MCP and IP joint axes, ranges and hand offsets in `vtuber-avatar/src/thumb.rs`,
elbow/radioulnar axes and offsets in `vtuber-avatar/src/arm_anatomy.rs`,
and girdle axes and offsets in `vtuber-avatar/src/girdle.rs`
are adapted from `myo_sim/models/arm/assets/myoarm_r_chain.xml` at
[MyoHub/myo_sim revision 93b0ca8f4ec90c9899ee7f05fee561e9911da91b](https://github.com/MyoHub/myo_sim/tree/93b0ca8f4ec90c9899ee7f05fee561e9911da91b).
Copyright 2025 Vikash Kumar, Vittorio Caggiano. Apache License, Version 2.0;
see [the retained license](vendor/mediapipe-rs/LICENSE).
The adaptation maps source joint axes to the VRM's authored thumb shaft/palm
frames, including left-hand reflection. The forearm adapter retains the radial offset and neutral carrying angle,
while mapping the resulting direction onto the fixed VRM forearm length. No MuJoCo runtime or meshes are included.

## CMU Graphics Lab shoulder range-of-motion data and Joint Limits

`crates/vtuber-avatar/src/data/cmu_shoulder_rom.{json,rs}` contains a derived
full-rotation shoulder k-DOP, fitted by
`tools/research/convert_cmu_shoulder_limits.py` to CMU ROM clips 74/13, 126/14,
127/02 and 143/21. The JSON records SHA-256 hashes and sample counts. The raw
ASF/AMC recordings are not included in this repository.

The data used in this project was obtained from mocap.cs.cmu.edu.
The database was created with funding from NSF EIA-0196217.

CMU permits copying, modification and redistribution without permission, and
inclusion in commercially sold products. The data itself may not be resold,
including in converted form. See [CMU](https://mocap.cs.cmu.edu/) and its
[FAQ](https://mocap.cs.cmu.edu/faqs.php). This derived constraint is incorporated
into the application; it is not a standalone data product.

The full-rotation k-DOP method and 13 directions follow Daniel Holden's
[Joint Limits](https://github.com/orangeduck/Joint-Limits/tree/951358f73a90c82ff4fa33c6d11969c1eb0b02e1),
Copyright (c) 2021 Daniel Holden, MIT. The implementation was adapted to Rust
and an offline ASF/AMC converter. See [the MIT terms](LICENSE).
Its LAFAN1-derived demonstration database and PosePrior data are not included
or used to fit these limits.

## Skeleton collision proxy references

`crates/vtuber-avatar/src/collision.rs` independently implements skeleton-based
capsule dimensions informed by [Wicked Engine, wiPhysics_Jolt.cpp](https://github.com/turanszkij/WickedEngine/blob/7f776d02094571dd2c8166c7e5879d5e93d2b642/WickedEngine/wiPhysics_Jolt.cpp#L1471-L1536)
(MIT, Copyright (c) 2026 Turánszki János). No Jolt or ragdoll code is included.
Upper-arm and forearm radii use .20 and .15 of their rest lengths; the torso
radius is .1 times object rest scale, at unit fatness. This is a standard proxy,
not a measurement of every avatar's body or clothing.

RusTuberV deliberately differs in capsule placement: torso links follow the
animated hips/spine/chest hierarchy; forearm centre lines reach the elbow and
wrist so the elbow has a full rounded cap. Existing MCP-based palm proxies are
retained. Optional missing MCPs leave the wrist protected by its forearm cap,
without claiming coverage of unknown fingers. Upper arms may overlap the torso;
forearms, palms and opposite arms are still checked, including swept paths.

The head uses a separate spherical proxy attached to the head bone, with a
standard skull radius of .1 times object rest scale and 10% extra radial
clearance. Its centre sits one unpadded radius above the head joint along model
up. This is a RusTuberV approximation independent of hair and render meshes;
all arm regions check it, including swept paths as the head moves.

Elbow target correction uses the shoulder--wrist swivel idea from Unzueta et al.,
[Full-body performance animation with Sequential Inverse Kinematics](https://doi.org/10.1016/j.gmod.2008.03.002),
Graphical Models 70 (2008), section 8. This is an independent bounded target
search, not their mesh collision detector or full SIK solver. It changes neither
the wrist target nor skeletal translations. Joint limits and collision checks
remain authoritative in the existing solver. Straight arms and circles with no
clear sampled target are left to that solver; a sampled target is not a proof
of anatomical or path feasibility. No extra contact clearance is imposed.

## Spout2 output (Windows)

`spout2-rs` 0.1.1 and `spout2-sys` 0.1.1: BSD-2-Clause, copyright
2026 Jaden Hills. The native package contains Spout 2.007.017 by Lynn Jarvis,
also BSD-2-Clause. Source and provenance: https://docs.rs/crate/spout2-rs/0.1.1/source/
and https://github.com/leadedge/Spout2 . The patched native source is retained in
`vendor/spout2-sys`; see its NOTICE for CLANG64 portability changes.
The Windows package includes all three license notices under `licenses/`.
The SDK is statically linked; no Spout DLL or SDK installation is required by
users. OBS's optional Spout receiver plugin is a separate application component,
not bundled or relicensed by RusTuberV.

The CLANG64 build also bundles MSYS2 libc++.dll (Apache-2.0 WITH LLVM-exception);
its license is included as licenses/LLVM-libcxx-LICENSE.txt.

## Syphon (macOS texture output)

- Source: https://github.com/syphon/syphon-framework
- Revision: f4761677a45b8034a3c2069ec0f3d2553da81fba
- License: BSD-3-Clause (framework); individual Metal source headers additionally
  credit Maxime Touroute and Philippe Chaurand, Tom Butterworth and Anton Marini.
- Built by `tools/build-syphon-macos.sh` and included as `Syphon.framework` in the
  macOS application. License: `licenses/Syphon-License.txt`.

Syphon Framework License:

Copyright 2010 bangnoise (Tom Butterworth) & vade (Anton Marini).
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

* Neither the name of the Syphon Project nor the names of its contributors
may be used to endorse or promote products derived from this software
without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
