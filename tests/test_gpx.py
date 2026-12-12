import pytest

from race_agent.gpx import GPXError, flat_course, haversine_m, parse_gpx

MINI = """<?xml version="1.0"?><gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><name>Mini</name><trkseg>
<trkpt lat="45.0" lon="1.0"><ele>100</ele></trkpt>
<trkpt lat="45.0045" lon="1.0"><ele>150</ele></trkpt>
<trkpt lat="45.009" lon="1.0"><ele>120</ele></trkpt>
</trkseg></trk></gpx>"""


def test_haversine_one_degree_latitude():
    assert haversine_m(0, 0, 1, 0) == pytest.approx(111_195, rel=1e-3)


def test_sample_trail_gpx(sample_gpx):
    c = parse_gpx(sample_gpx)
    assert c.name == "Surrey Hills Trail 25K (sample)"
    assert c.distance_km == pytest.approx(25.0, abs=0.1)
    assert c.is_loop and c.has_elevation
    assert 500 < c.gain_m < 1000
    assert abs(c.gain_m - c.loss_m) < 30  # loop: what goes up comes down
    assert len(c.segments) == 25
    assert sum(s.gain_m for s in c.segments) == pytest.approx(c.gain_m, abs=1)


def test_inline_xml_and_route_points():
    c = parse_gpx(xml_text=MINI)
    assert c.name == "Mini" and c.distance_km == pytest.approx(1.0, abs=0.01)
    assert c.max_ele_m <= 150 and c.gain_m > 0
    rte = MINI.replace("trkpt", "rtept").replace("<trk>", "<rte>").replace("</trk>", "</rte>").replace("<trkseg>", "").replace("</trkseg>", "")
    assert parse_gpx(xml_text=rte).distance_km == pytest.approx(1.0, abs=0.01)


def test_missing_elevation_is_flat_not_invented():
    xml = MINI.replace("<ele>100</ele>", "").replace("<ele>150</ele>", "").replace("<ele>120</ele>", "")
    c = parse_gpx(xml_text=xml)
    assert not c.has_elevation and c.gain_m == 0 and c.min_ele_m is None and c.profile == []


@pytest.mark.parametrize("bad", ["not xml", "<kml/>", '<gpx><trk><trkseg><trkpt lat="1" lon="1"/></trkseg></trk></gpx>', '<gpx><wpt lat="999" lon="0"/><trkpt lat="999" lon="0"/></gpx>'])
def test_bad_gpx_raises(bad):
    with pytest.raises(GPXError):
        parse_gpx(xml_text=bad)


def test_flat_course_segments():
    c = flat_course(5.02)
    assert len(c.segments) == 5 and c.segments[-1].end_km == pytest.approx(5.02)
