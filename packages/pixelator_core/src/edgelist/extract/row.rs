/// Index of a marker in the panel's marker list.
pub type MarkerIdx = i32;

/// A UMI, encoded with 2 bits per base.
pub type Umi = u64;

/// A validated edgelist row, ready to be pushed into the
/// [`RowBuffer`](super::super::row_buffer::RowBuffer).
///
/// Marker fields are panel indices, not sequences or ids: the panel
/// lookup resolves each pid to its dictionary index, which the buffer stores
/// directly and dictionary-encodes at flush.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    pub marker_idx1: MarkerIdx,
    pub marker_idx2: MarkerIdx,
    pub umi1: Umi,
    pub umi2: Umi,
}
