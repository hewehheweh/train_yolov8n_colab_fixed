from scripts.prepare_deeppcb import parse_label_line

def test_numeric_class_1_maps_to_open():
    assert parse_label_line("10 20 30 40 1") == (10.0, 20.0, 30.0, 40.0, 0)

def test_numeric_class_6_maps_to_pin_hole():
    assert parse_label_line("10 20 30 40 6") == (10.0, 20.0, 30.0, 40.0, 5)

def test_named_class():
    assert parse_label_line("10 20 30 40 open")[-1] == 0
