//! Compare-exchange sequences of the median filters, written out so every index is a literal and the
//! compiler keeps all lanes in vector registers.
//!
//! `column*` sorts one column of a window, smallest first. `median*_of_columns` returns the median of a window
//! whose columns are sorted, stored as `v[side * column + rank]`. The latter were found by a randomised search
//! that removes and rewires exchanges of a sorting network; the 0-1 test in `median.rs` proves them on every
//! input with sorted columns. Exchanges whose results are partly unused compile to one `min` or `max`.

/// Sorts a column of 3.
macro_rules! column3 {
    ($v:ident, $ex:ident) => {
        network!($v, $ex;
        (0,1), (1,2), (0,1),
        );
    };
}

/// Sorts a column of 5.
macro_rules! column5 {
    ($v:ident, $ex:ident) => {
        network!($v, $ex;
        (0,1), (3,4), (2,4), (2,3), (1,4), (0,3), (0,2), (1,3),
        (1,2),
        );
    };
}

/// The median of 9 values in 3 sorted columns (12 `min` / `max`).
macro_rules! median9_of_columns {
    ($v:ident, $ex:ident) => {{
        network!($v, $ex;
        (2,8), (2,5), (1,7), (0,3), (1,4), (4,7), (3,6), (4,2),
        (2,6), (2,4),
        );
        $v[4]
    }};
}

/// The median of 25 values in 5 sorted columns (94 `min` / `max`).
macro_rules! median25_of_columns {
    ($v:ident, $ex:ident) => {{
        network!($v, $ex;
        (9,23), (16,20), (7,21), (9,11), (1,12), (14,15), (8,22), (3,11),
        (13,22), (24,19), (18,21), (12,14), (4,5), (4,12), (0,12), (18,8),
        (2,13), (8,10), (14,23), (9,0), (17,6), (0,16), (1,7), (21,22),
        (13,21), (13,24), (10,14), (19,15), (10,12), (3,10), (3,8), (5,24),
        (5,7), (5,16), (18,20), (16,17), (12,20), (7,20), (6,10), (2,12),
        (14,19), (8,18), (6,13), (10,14), (2,5), (10,18), (11,18), (12,17),
        (11,13), (7,11), (17,13), (10,5), (7,12), (5,16), (6,16), (11,17),
        (11,16), (11,12), (12,16),
        );
        $v[12]
    }};
}

macro_rules! network {
    ($v:ident, $ex:ident; $(($a:literal, $b:literal)),* $(,)?) => {
        $( $ex($v, $a, $b); )*
    };
}
