//! The AI tools as the user knows them, and which a kind of device offers:
//! what a model's download question and a missing model's message name, so
//! a phone never names a tool it does not have.

use crate::AiModel;

/// An AI tool, by the name its button shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AiTool {
    EnhanceQuality,
    ReduceImageNoise,
    RemoveFlicker,
    OpticalFlow,
    Relight,
    AutoReframe,
    AutoBeats,
    ReduceNoise,
    EnhanceVoice,
    IsolateVoice,
}

impl AiTool {
    /// Every tool, in the order the desktop lists them.
    pub const ALL: [Self; 10] = [
        Self::EnhanceQuality,
        Self::ReduceImageNoise,
        Self::RemoveFlicker,
        Self::OpticalFlow,
        Self::Relight,
        Self::AutoReframe,
        Self::AutoBeats,
        Self::ReduceNoise,
        Self::EnhanceVoice,
        Self::IsolateVoice,
    ];

    /// Its name, as its button shows it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::EnhanceQuality => "Enhance quality",
            Self::ReduceImageNoise => "Reduce image noise",
            Self::RemoveFlicker => "Remove flicker",
            Self::OpticalFlow => "Optical flow",
            Self::Relight => "Relight",
            Self::AutoReframe => "Auto reframe",
            Self::AutoBeats => "Auto beats",
            Self::ReduceNoise => "Reduce noise",
            Self::EnhanceVoice => "Enhance voice",
            Self::IsolateVoice => "Isolate voice",
        }
    }

    /// The model it loads; none for Remove flicker.
    #[must_use]
    pub const fn model(self) -> Option<AiModel> {
        match self {
            Self::EnhanceQuality => Some(AiModel::Enhance),
            Self::ReduceImageNoise => Some(AiModel::Denoise),
            Self::RemoveFlicker => None,
            Self::OpticalFlow => Some(AiModel::Interpolate),
            Self::Relight | Self::AutoReframe => Some(AiModel::Depth),
            Self::AutoBeats => Some(AiModel::Beats),
            Self::ReduceNoise | Self::EnhanceVoice | Self::IsolateVoice => Some(AiModel::Voice),
        }
    }
}

/// A kind of device, by the AI tools it offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Device {
    /// Every tool.
    Desktop,
    /// Only the tools light enough per frame for a phone: Enhance quality,
    /// Reduce image noise, Optical flow and Relight stay on the desktop.
    /// The voice tools run on a phone as they do on the desktop.
    Phone,
}

impl Device {
    /// The AI tools it offers.
    #[must_use]
    pub const fn tools(self) -> &'static [AiTool] {
        match self {
            Self::Desktop => &AiTool::ALL,
            Self::Phone => &[
                AiTool::RemoveFlicker,
                AiTool::AutoReframe,
                AiTool::AutoBeats,
                AiTool::ReduceNoise,
                AiTool::EnhanceVoice,
                AiTool::IsolateVoice,
            ],
        }
    }

    /// Whether one of its tools loads `model`.
    #[must_use]
    pub fn loads(self, model: AiModel) -> bool {
        self.tools().iter().any(|tool| tool.model() == Some(model))
    }

    /// Whether it offers `tool`.
    #[must_use]
    pub fn offers(self, tool: AiTool) -> bool {
        self.tools().contains(&tool)
    }
}

/// `names` as a sentence lists them: "a", "a and b", "a, b and c".
pub(crate) fn listed(names: &[&str]) -> String {
    match names {
        [] => String::new(),
        [one] => (*one).to_owned(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_phone_offers_only_its_light_tools_and_the_desktop_all() {
        assert_eq!(Device::Desktop.tools(), &AiTool::ALL);
        assert!(Device::Phone.offers(AiTool::AutoReframe));
        assert!(!Device::Phone.offers(AiTool::Relight));
        assert!(!Device::Phone.offers(AiTool::EnhanceQuality));
        assert!(Device::Phone.loads(AiModel::Depth));
        assert!(!Device::Phone.loads(AiModel::Denoise));
        assert!(Device::Phone.loads(AiModel::Voice));
        for device in [Device::Desktop, Device::Phone] {
            assert_eq!(
                AiModel::Voice.tools_on(device),
                "Reduce noise, Enhance voice and Isolate voice"
            );
        }
        assert!(
            AiModel::ALL
                .iter()
                .all(|model| Device::Desktop.loads(*model))
        );
    }

    #[test]
    fn names_are_listed_as_a_sentence() {
        assert_eq!(listed(&[]), "");
        assert_eq!(listed(&["a"]), "a");
        assert_eq!(listed(&["a", "b"]), "a and b");
        assert_eq!(listed(&["a", "b", "c"]), "a, b and c");
    }
}
