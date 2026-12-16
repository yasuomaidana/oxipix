//! Compare-exchange sequences of the median filters, written out so every index is a literal and the
//! compiler keeps all lanes in vector registers.
//!
//! `column*` sorts one column, smallest first. `median*_shared` returns the ranks of the values shared by two
//! windows that can still be a median, from sorted columns stored as `v[height * column + rank]`.
//! `median*_of_shared` selects the median from those ascending values followed by the rest of one window. The
//! networks were found by a randomised search that removes and rewires exchanges of a sorting network; the 0-1
//! tests of the filters prove them. Exchanges whose results are partly unused compile to one `min` or `max`.

/// Sorts a column of 3.
macro_rules! column3 {
    ($v:ident, $ex:ident) => {
        network!($v, $ex;
        (0,1), (1,2), (0,1),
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

/// Sorts a column of 4.
macro_rules! column4 {
    ($v:ident, $ex:ident) => {
        network!($v, $ex;
        (0,1), (2,3), (0,2), (1,3), (1,2),
        );
    };
}

/// Ranks 7 to 12 of 20 values in 5 sorted columns of 4 (98 `min` / `max`).
macro_rules! median25_shared {
    ($v:ident, $ex:ident) => {{
        network!($v, $ex;
        (3,7), (11,13), (6,2), (8,12), (17,5), (10,12), (0,4), (18,4),
        (13,7), (13,19), (5,1), (13,14), (11,9), (11,0), (13,12), (15,3),
        (13,10), (4,2), (6,16), (14,1), (17,5), (13,17), (12,2), (9,5),
        (16,4), (12,17), (15,14), (15,0), (12,18), (4,5), (15,6), (10,4),
        (16,8), (9,6), (0,18), (4,14), (14,19), (8,18), (3,1), (12,9),
        (6,0), (14,5), (14,3), (10,8), (14,4), (17,18), (0,17), (14,8),
        (14,0), (18,4), (17,8), (9,10), (10,6), (17,0), (8,18), (6,14),
        );
        [$v[6], $v[14], $v[17], $v[0], $v[8], $v[18]]
    }};
}

/// The median of 5x5 from 6 shared values and 5 of its own (22 `min` / `max`).
macro_rules! median25_of_shared {
    ($v:ident, $ex:ident) => {{
        network!($v, $ex;
        (5,6), (8,7), (8,1), (5,3), (10,1), (2,1), (3,7), (5,10),
        (10,3), (2,10), (0,3), (4,1), (9,10), (3,4), (3,10), (9,3),
        );
        $v[3]
    }};
}

macro_rules! network {
    ($v:ident, $ex:ident; $(($a:literal, $b:literal)),* $(,)?) => {
        $( $ex($v, $a, $b); )*
    };
}
