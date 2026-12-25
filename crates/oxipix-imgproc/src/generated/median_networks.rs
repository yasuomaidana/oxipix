//! Compare-exchange sequences of the median filters, written out so every index is a literal and the
//! compiler keeps all lanes in vector registers.
//!
//! `column*` sorts one column, smallest first. `median*_shared` returns the ranks of the values shared by two
//! windows that can still be a median, from sorted columns stored as `v[height * column + rank]`.
//! `median*_of_shared` selects the median from those ascending values followed by the rest of one window. The
//! networks were found by a randomised search that removes and rewires exchanges of a sorting network; the 0-1
//! tests of the filters prove them. Exchanges whose results are partly unused compile to one `min` or `max`.

/// Ranks 1 to 4 of 6 values in 3 sorted columns of 2 (16 `min` / `max`).
macro_rules! median9_shared {
    ($v:ident, $ex:ident) => {{
        network!($v, $ex;
        (3,5), (3,0), (4,2), (1,0), (3,4), (5,0), (1,2), (5,2),
        (4,1),
        );
        [$v[4], $v[1], $v[5], $v[2]]
    }};
}

/// The median of 3x3 from 4 shared values and 3 of its own (10 `min` / `max`).
macro_rules! median9_of_shared {
    ($v:ident, $ex:ident) => {{
        network!($v, $ex;
        (4,5), (3,4), (5,2), (3,1), (1,5), (5,6), (1,5), (0,5),
        );
        $v[5]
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
        (18,5), (8,12), (2,13), (15,5), (0,16), (1,14), (6,14), (10,19),
        (2,12), (15,13), (12,16), (13,19), (18,9), (11,13), (11,7), (12,4),
        (9,3), (17,1), (2,18), (6,9), (1,9), (15,10), (12,8), (10,16),
        (13,14), (8,17), (18,1), (7,16), (18,0), (15,4), (4,1), (7,9),
        (17,6), (3,5), (15,17), (11,10), (7,1), (13,3), (17,0), (17,11),
        (13,10), (10,1), (0,6), (13,7), (4,11), (9,3), (4,0), (10,7),
        (13,0), (7,9), (11,6), (10,6), (11,0), (11,13), (10,0), (6,7),
        );
        [$v[11], $v[13], $v[10], $v[0], $v[6], $v[7]]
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
