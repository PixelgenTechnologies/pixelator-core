use std::fmt;

use rand::distr::weighted;

/// Returned when the Leiden algorithm cannot run with the parameters it was given.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LeidenError {
    /// A floating-point parameter was NaN or infinite.
    NonFiniteParameter { name: &'static str, value: f64 },
    /// The move scores of a node could not be turned into a sampling distribution.
    InvalidMoveWeights(weighted::Error),
}

impl fmt::Display for LeidenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LeidenError::NonFiniteParameter { name, value } => {
                write!(f, "`{name}` must be a finite number, got {value}")
            }
            LeidenError::InvalidMoveWeights(err) => {
                write!(f, "cannot sample a community from the move scores: {err}")
            }
        }
    }
}

impl std::error::Error for LeidenError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LeidenError::NonFiniteParameter { .. } => None,
            LeidenError::InvalidMoveWeights(err) => Some(err),
        }
    }
}

impl From<weighted::Error> for LeidenError {
    fn from(err: weighted::Error) -> Self {
        LeidenError::InvalidMoveWeights(err)
    }
}

/// Fails with [`LeidenError::NonFiniteParameter`] naming `name` when `value` is NaN or infinite.
pub fn ensure_finite(name: &'static str, value: f64) -> Result<(), LeidenError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(LeidenError::NonFiniteParameter { name, value })
    }
}
