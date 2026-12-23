//! The types whose JSON form is an object. serde reads a struct, and a tagged enum, also from a list of its fields
//! in order, which the JSON form is not (`spec/v0.3.md` §1.5).

use serde::de::{Deserializer, Visitor};

/// Defines a type that is read from a JSON object only, and written as one. `$name` is the type's name, which serde
/// shows in an error; another one does not compile.
///
/// serde has no option for this. So the derived reader belongs to `Form`, a copy of the type that is private to its
/// `Deserialize` and builds the type itself, and every reader of the type goes through [`ObjectOnly`].
macro_rules! object_form {
    ($name:literal, {
        $(#[doc = $doc:literal])*
        #[derive($($derive:ident),+)]
        #[serde($($form:tt)+)]
        pub $kind:tt $type:ident { $($body:tt)* }
    }) => {
        $(#[doc = $doc])*
        #[derive($($derive,)+ serde::Serialize)]
        #[serde($($form)+)]
        pub $kind $type { $($body)* }

        impl<'de> serde::Deserialize<'de> for $type {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                #[derive(serde::Deserialize)]
                #[serde(remote = $name, $($form)+)]
                #[allow(dead_code)]
                $kind Form { $($body)* }

                Form::deserialize($crate::object_form::ObjectOnly(deserializer))
            }
        }
    };
}

/// Reads a JSON object, whatever the reader asks for, and so refuses every other JSON type.
pub(crate) struct ObjectOnly<D>(pub(crate) D);

impl<'de, D: Deserializer<'de>> Deserializer<'de> for ObjectOnly<D> {
    type Error = D::Error;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_map(visitor)
    }

    fn is_human_readable(&self) -> bool {
        self.0.is_human_readable()
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf option unit
        unit_struct newtype_struct seq tuple tuple_struct map struct enum identifier ignored_any
    }
}
