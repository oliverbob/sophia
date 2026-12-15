//! Tokenizer errors.

#[derive(Debug)]
pub enum Error {
    MissingKey(&'static str),
    InvalidUtf8,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::MissingKey(k) => write!(f, "missing metadata key: {k}"),
            Error::InvalidUtf8 => write!(f, "invalid UTF-8 in token"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;