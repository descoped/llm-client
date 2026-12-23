//! The names of the closed vocabularies: how configuration and JSON write each value.

/// Gives a closed enum its list of values, its names and its parser from one table. The `match`
/// is exhaustive, so a new variant does not compile until it has a name.
macro_rules! closed_names {
    ($type:ident, $what:literal, { $($variant:ident => $name:literal),+ $(,)? }) => {
        impl $type {
            /// Every value.
            pub const ALL: [$type; [$($name),+].len()] = [$($type::$variant),+];

            /// The name that configuration and JSON use.
            pub fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $name),+
                }
            }
        }

        /// Reads the name [`as_str`](Self::as_str) gives. An unknown one is
        /// [`LlmProviderError::Configuration`](crate::error::LlmProviderError::Configuration), and
        /// the message lists the names there are.
        impl std::str::FromStr for $type {
            type Err = $crate::error::LlmProviderError;

            fn from_str(name: &str) -> Result<Self, Self::Err> {
                match name {
                    $($name => Ok(Self::$variant),)+
                    _ => Err($crate::error::LlmProviderError::configuration(format!(
                        "unknown {} {name:?}: expected one of {}",
                        $what,
                        [$($name),+].join(", "),
                    ))),
                }
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use std::fmt::Debug;
    use std::str::FromStr;

    use serde::Serialize;

    use crate::error::LlmProviderError;

    /// Every value is written in JSON as its name and is read back from it.
    fn check<T>(all: &[T], name: fn(T) -> &'static str)
    where
        T: Copy + Debug + PartialEq + Serialize + FromStr<Err = LlmProviderError>,
    {
        for &value in all {
            assert_eq!(serde_json::to_value(value).unwrap(), name(value));
            assert_eq!(name(value).parse::<T>().unwrap(), value);
        }
        for unknown in ["", "no such name", &name(all[0]).to_uppercase(), " "] {
            let error = unknown.parse::<T>().unwrap_err();
            let LlmProviderError::Configuration { message } = &error else {
                panic!("{error:?}");
            };
            for &value in all {
                assert!(message.contains(name(value)), "{message}");
            }
        }
    }

    #[test]
    fn a_closed_vocabulary_is_listed_named_and_read_by_name() {
        macro_rules! check_all {
            ($($type:path),+ $(,)?) => { $(check(&<$type>::ALL, <$type>::as_str);)+ };
        }
        check_all!(
            crate::ChatCapability,
            crate::ComputerEnvironment,
            crate::ImageBackground,
            crate::ImageFormat,
            crate::Operation,
            crate::CallOutcome,
            crate::ProviderAuthMode,
            crate::ProviderKind,
            crate::QuestionType,
            crate::RateLimitReason,
            crate::ReasoningEffort,
            crate::ReasoningField,
            crate::RetrySource,
            crate::Role,
            crate::SpeechFormat,
            crate::UpstreamTimeoutPhase,
            crate::AimdKey,
        );
    }

    #[test]
    fn an_unknown_name_is_told_which_names_there_are() {
        assert_eq!(
            "hgih"
                .parse::<crate::ReasoningEffort>()
                .unwrap_err()
                .to_string(),
            "configuration error: unknown reasoning effort \"hgih\": expected one of none, \
             minimal, low, medium, high, xhigh, max"
        );
    }
}
