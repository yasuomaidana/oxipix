#!/usr/bin/env python3
"""Writes contours.txt, the answers of OpenCV that tests/opencv_golden.rs compares with.

    python3 gen_contours_golden.py > contours.txt        # needs opencv-python 5.1.0

A `mask` record is a picture (`#` is ink), followed by what `findContours` (RETR_LIST, CHAIN_APPROX_NONE) returns for
it and by `approxPolyDP` (closed) of each of those contours at several tolerances. A `chain` record is a list of points
that no small picture can give, with its polygons. A `noise` record holds only a hash of all that, for larger pictures
that the test draws again. The lines keep OpenCV's order.
"""
import cv2
import numpy as np

VERSION = "5.1.0"
TOLERANCES = (0.0, 0.375, 1.0, 1.5, 3.0)
INK = 255


def canvas(width, height):
    return np.zeros((height, width), np.uint8)


def boxes(width, height, *corners):
    """Filled boxes (x0, y0, x1, y1), the last pixel included; each one inverts what is below it."""
    img = canvas(width, height)
    for x0, y0, x1, y1 in corners:
        img[y0:y1 + 1, x0:x1 + 1] ^= INK
    return img


def text(word, width, height, scale, thickness):
    img = canvas(width, height)
    cv2.putText(img, word, (2, height - 8), cv2.FONT_HERSHEY_DUPLEX, scale, INK, thickness, cv2.LINE_8)
    return img


def lines(width, height, *segments):
    """One-pixel lines."""
    img = canvas(width, height)
    for x0, y0, x1, y1 in segments:
        cv2.line(img, (x0, y0), (x1, y1), INK, 1, cv2.LINE_8)
    return img


def discs(width, height, *circles):
    """Discs (x, y, radius), each inverting what is below it."""
    img = canvas(width, height)
    for x, y, radius in circles:
        img ^= cv2.circle(canvas(width, height), (x, y), radius, INK, cv2.FILLED)
    return img


def noise(width, height, level):
    """Ink where a linear congruential generator's top byte is below `level`; the test has the same one."""
    state, values = 0x9E3779B9, []
    for _ in range(width * height):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        values.append(INK if state >> 24 < level else 0)
    return np.array(values, np.uint8).reshape(height, width)


def masks():
    yield "empty", canvas(5, 4)
    yield "all_ink", canvas(7, 5) + np.uint8(INK)
    yield "one_pixel_picture", canvas(1, 1) + np.uint8(INK)
    yield "dot", boxes(5, 5, (2, 2, 2, 2))
    yield "two_pixels", boxes(6, 4, (2, 1, 3, 1))
    yield "four_pixels", boxes(6, 6, (2, 2, 3, 3))
    # Letters with holes.
    yield "letters_with_holes", text("AB80", 78, 34, 0.9, 1)
    yield "bold_letters", text("Rg&", 74, 40, 1.0, 3)
    yield "hole_of_one_pixel", boxes(7, 7, (1, 1, 5, 5), (3, 3, 3, 3))
    yield "square_with_a_hole", boxes(32, 32, (0, 0, 31, 31), (10, 10, 21, 21))
    yield "two_holes_one_pixel_apart", boxes(13, 8, (1, 1, 11, 6), (3, 3, 5, 4), (7, 3, 9, 4))
    yield "holes_touching_at_a_corner", boxes(11, 11, (1, 1, 9, 9), (3, 3, 4, 4), (5, 5, 7, 7))
    yield "hole_open_at_a_corner", boxes(9, 9, (1, 1, 7, 7), (3, 3, 6, 6), (7, 7, 7, 7))
    # Touching shapes.
    yield "corner_to_corner", boxes(12, 12, (1, 1, 5, 5), (6, 6, 10, 10))
    yield "side_by_side", boxes(14, 9, (1, 1, 5, 6), (6, 3, 11, 7))
    yield "gap_of_one_pixel", boxes(13, 8, (1, 1, 5, 6), (7, 1, 11, 6))
    yield "joined_by_a_line", boxes(17, 9, (1, 1, 5, 7), (6, 4, 10, 4), (11, 1, 15, 7))
    yield "touching_discs", discs(34, 20, (9, 9, 7), (24, 10, 8))
    yield "touching_diagonal_dots", np.array([[INK * ((x + y) % 2) for x in range(7)] for y in range(6)], np.uint8)
    # One-pixel lines.
    yield "horizontal_line", lines(12, 3, (2, 1, 9, 1))
    yield "vertical_line", lines(3, 12, (1, 2, 1, 9))
    yield "diagonal_line", lines(10, 10, (1, 1, 8, 8))
    yield "slanted_line", lines(20, 9, (1, 1, 18, 6))
    yield "cross", lines(11, 11, (5, 1, 5, 9), (1, 5, 9, 5))
    yield "letter_t", lines(11, 9, (1, 1, 9, 1), (5, 1, 5, 7))
    yield "one_pixel_box", lines(12, 9, (1, 1, 10, 1), (10, 1, 10, 7), (10, 7, 1, 7), (1, 7, 1, 1))
    yield "one_pixel_diamond", lines(11, 11, (5, 1, 9, 5), (9, 5, 5, 9), (5, 9, 1, 5), (1, 5, 5, 1))
    yield "box_with_a_tail", lines(18, 9, (1, 1, 8, 1), (8, 1, 8, 7), (8, 7, 1, 7), (1, 7, 1, 1), (8, 4, 16, 4))
    yield "table_grid", lines(19, 13, *((x, 0, x, 12) for x in (0, 6, 12, 18)), *((0, y, 18, y) for y in (0, 4, 12)))
    # Shapes at the border of the picture.
    yield "frame_on_the_border", boxes(14, 10, (0, 0, 13, 9), (1, 1, 12, 8))
    yield "in_every_corner", boxes(14, 11, (0, 0, 2, 2), (11, 0, 13, 3), (0, 8, 3, 10), (12, 9, 13, 10))
    yield "on_every_side", boxes(15, 13, (5, 0, 8, 2), (0, 5, 2, 8), (12, 4, 14, 9), (4, 10, 10, 12))
    yield "notch_open_to_the_border", boxes(12, 9, (0, 0, 11, 8), (4, 0, 7, 4), (0, 6, 1, 7))
    yield "one_row", boxes(12, 1, (0, 0, 2, 0), (4, 0, 4, 0), (6, 0, 11, 0))
    yield "one_column", boxes(1, 12, (0, 0, 0, 2), (0, 4, 0, 4), (0, 6, 0, 11))
    yield "discs_cut_by_the_border", discs(30, 24, (2, 3, 8), (28, 20, 9), (2, 3, 4))
    # Nested shapes.
    yield "nested_boxes", boxes(23, 21, *((i, i, 22 - i, 20 - i) for i in (1, 3, 5, 6, 8, 9)))
    yield "nested_discs", discs(44, 42, *((21, 20, r) for r in (19, 15, 11, 7, 3)))
    yield "islands_in_a_hole", boxes(26, 16, (1, 1, 24, 14), (3, 3, 22, 12), (5, 5, 9, 9), (7, 7, 7, 7), (13, 5, 13, 5),
                                     (15, 8, 20, 10))
    yield "island_touching_its_ring", boxes(12, 12, (1, 1, 10, 10), (3, 3, 8, 8), (3, 3, 5, 5))
    yield "sparse_noise", noise(24, 18, 70)
    yield "dense_noise", noise(24, 18, 170)
    yield "even_noise", noise(31, 23, 128)


def chains():
    """Closed contours beyond the coordinates of a small picture, and points a border never has."""
    angles = np.arange(0, 360, 4) * np.pi / 180
    wave = 1 + 0.2 * np.sin(5 * angles)
    stars = [
        ("star", 300, 400),
        ("large_star", 15000, 16000),
        ("star_around_zero", 9000, 0),
        ("star_up_to_32767", 13600, 16384),
        # Its squared distances need more than 32 bits.
        ("star_up_to_61800", 24000, 33000),
    ]
    for name, radius, centre in stars:
        xs, ys = centre + radius * wave * np.cos(angles), centre + radius * wave * np.sin(angles)
        yield name, [(round(x), round(y)) for x, y in zip(xs, ys)]
    yield "one_point", [(3, 4)]
    yield "two_points", [(3, 4), (9, 4)]
    yield "three_points", [(0, 0), (6, 1), (12, 0)]
    yield "equal_points", [(5, 5)] * 4
    # The last walk around the polygon leaves two vertices.
    yield "thin_triangle", [(5, 20), (0, 1), (19, 10), (17, 14)]
    # The farthest point of a chain lies beyond the end of its chord.
    yield "beyond_the_chord", [(0, 0), (10, 1), (24, 2), (12, 3), (11, 9), (-8, 5), (-3, 2)]


NOISE = [(width, height, level) for width, height in ((211, 157), (640, 60)) for level in (40, 128, 200)]


def contours_of(img):
    found, _ = cv2.findContours(img, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return [c.reshape(-1, 2) for c in found]


def simplified(points, tolerance):
    chain = np.array(points, np.int32).reshape(-1, 1, 2)
    return cv2.approxPolyDP(chain, tolerance, True).reshape(-1, 2)


def show(points):
    return " ".join(f"{x},{y}" for x, y in points)


def record(chain):
    """The lines of one contour: its points, then its polygon at each tolerance."""
    polygons = [f"poly {tolerance} {show(simplified(chain, tolerance))}" for tolerance in TOLERANCES]
    return [f"contour {show(chain)}", *polygons]


def digest(found):
    """FNV-1a over 64-bit words: for the contour and each of its polygons the length and the coordinates."""
    state = 0xCBF29CE484222325
    for contour in found:
        for chain in (contour, *(simplified(contour, t) for t in TOLERANCES)):
            for word in (len(chain), *(int(v) for v in np.ravel(chain))):
                state = ((state ^ word) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return state


def main():
    if cv2.__version__ != VERSION:
        raise SystemExit(f"needs OpenCV {VERSION}, found {cv2.__version__}")
    print(f"# OpenCV {VERSION}, written by gen_contours_golden.py")
    for name, img in masks():
        print(f"mask {name}")
        for row in img:
            print("row " + "".join("#" if v else "." for v in row))
        for contour in contours_of(img):
            print(*record(contour), sep="\n")
    for name, chain in chains():
        print(f"chain {name}", *record(chain), sep="\n")
    for width, height, level in NOISE:
        found = contours_of(noise(width, height, level))
        print(f"noise {width} {height} {level} {len(found)} {digest(found):016x}")


if __name__ == "__main__":
    main()
