//! Bundled fonts with explicit language-first fallback and variable weight 400.
use crate::settings::UiLanguage;
use bevy::prelude::*;
use bevy::text::FontSource;

#[derive(Resource)]
pub(crate) struct UiFonts([Handle<Font>; 3]);

pub(crate) fn load_fonts(mut commands: Commands, mut fonts: ResMut<Assets<Font>>) {
    let mut load = |bytes: &[u8]| fonts.add(Font::from_bytes(bytes.to_vec()));
    commands.insert_resource(UiFonts([
        load(include_bytes!(
            "../../../../assets/fonts/LINESeedJP_A_OTF_Rg.otf"
        )),
        load(include_bytes!("../../../../assets/fonts/LINESeedKR-Rg.otf")),
        load(include_bytes!(
            "../../../../assets/fonts/NotoSansCJKsc-VF.otf"
        )),
    ]));
}
impl UiFonts {
    pub(crate) fn text(&self, language: UiLanguage, size: f32) -> TextFont {
        let [jp, kr, zh] = &self.0;
        let order = match language {
            UiLanguage::Ja | UiLanguage::En => [jp, kr, zh],
            UiLanguage::Ko => [kr, jp, zh],
            UiLanguage::Zh | UiLanguage::ZhHant => [zh, jp, kr],
        };
        TextFont {
            font: FontSource::List(
                order
                    .into_iter()
                    .map(|font| FontSource::Handle(font.clone()))
                    .collect(),
            ),
            weight: FontWeight::NORMAL,
            ..TextFont::from_font_size(size)
        }
    }
}
