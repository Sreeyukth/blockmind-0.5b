import json

from blockmind.experiments.run_m5_baselines import main
from blockmind.seeds import TEST_SEEDS


def test_refuses_test_seeds_without_flag(tmp_path):
    assert main(["--out-dir", str(tmp_path)]) == 2
    assert not any(tmp_path.iterdir())


def test_writes_all_baselines_on_first_test_seeds(tmp_path):
    rc = main(["--allow-test-seeds", "--n", "2", "--max-pieces", "5", "--workers", "1", "--out-dir", str(tmp_path)])
    assert rc == 0
    summary = json.loads((tmp_path / "baselines_test2_summary.json").read_text())
    labels = [r["label"] for r in summary["runs"]]
    assert labels == ["random", "heuristic-1ply-tuned", "lines-teacher-2ply", "score-teacher-2ply"]
    for label in labels:
        games = json.loads((tmp_path / f"{label}_test2.json").read_text())["games"]
        assert [g["seed"] for g in games] == list(TEST_SEEDS)[:2]
        assert all(g["pieces_placed"] == 5 for g in games)


def test_report_replays_games_and_rejects_tampered_records(tmp_path):
    import pytest

    from blockmind.experiments import m5_report

    args = ["--allow-test-seeds", "--n", "3", "--max-pieces", "30", "--workers", "1", "--out-dir", str(tmp_path)]
    assert main(args) == 0
    assert m5_report.main(["--dir", str(tmp_path), "--n", "3"]) == 0
    rows = json.loads((tmp_path / "m5_summary.json").read_text())["agents"]
    assert [r["label"] for r in rows] == ["random", "heuristic-1ply-tuned", "lines-teacher-2ply", "score-teacher-2ply"]
    assert (tmp_path / "m5_results.svg").read_text().startswith("<svg")

    path = tmp_path / "lines-teacher-2ply_test3.json"
    data = json.loads(path.read_text())
    data["games"][0]["score"] += 100
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit, match="replay mismatch"):
        m5_report.main(["--dir", str(tmp_path), "--n", "3"])


def test_seed_offset_selects_later_test_seeds(tmp_path):
    rc = main(["--allow-test-seeds", "--n", "2", "--seed-offset", "100", "--max-pieces", "4", "--workers", "1",
               "--out-dir", str(tmp_path)])
    assert rc == 0
    summary = json.loads((tmp_path / "baselines_test2_summary.json").read_text())
    assert {r["seed_set"] for r in summary["runs"]} == {"TEST_SEEDS[100:102]"}
    games = json.loads((tmp_path / "random_test2.json").read_text())["games"]
    assert [g["seed"] for g in games] == [9_000_100, 9_000_101]


def test_seed_offset_out_of_range_is_refused(tmp_path):
    assert main(["--allow-test-seeds", "--n", "2", "--seed-offset", "1000", "--out-dir", str(tmp_path)]) == 2
    assert main(["--allow-test-seeds", "--n", "2", "--seed-offset", "-1", "--out-dir", str(tmp_path)]) == 2
    assert not any(tmp_path.iterdir())


def test_eval_llm_refuses_bad_seed_offset_before_loading_a_model(tmp_path, capsys):
    from blockmind.experiments import eval_llm

    base = ["--model", "unused", "--seed-set", "DEV_SEEDS", "--out", str(tmp_path / "x.json")]
    assert eval_llm.main([*base, "--seed-offset", "-1"]) == 2
    assert eval_llm.main([*base, "--seed-offset", "10000000"]) == 2
    assert not (tmp_path / "x.json").exists()


def test_report_scales_axes_to_horizon_and_rejects_mixed_seeds(tmp_path):
    import pytest

    from blockmind.experiments import m5_report

    args = ["--allow-test-seeds", "--n", "2", "--seed-offset", "100", "--max-pieces", "40", "--workers", "1",
            "--out-dir", str(tmp_path)]
    assert main(args) == 0
    assert m5_report.main(["--dir", str(tmp_path), "--n", "2", "--decision", "D-029"]) == 0
    md = (tmp_path / "m5_summary.md").read_text()
    assert md.startswith("# M5 final evaluation: 2 TEST_SEEDS (9,000,100–9,000,101), 40 pieces (D-029)")
    svg = (tmp_path / "m5_results.svg").read_text()
    assert "2 held-out games, 40 pieces max" in svg
    assert ">3,200</text>" in svg and ">16</text>" in svg  # score axis 80/piece, lines axis 0.4/piece

    path = tmp_path / "random_test2.json"
    data = json.loads(path.read_text())
    other = tmp_path / "other"
    assert main(["--allow-test-seeds", "--n", "2", "--max-pieces", "40", "--workers", "1",
                 "--out-dir", str(other)]) == 0
    data["games"] = json.loads((other / "random_test2.json").read_text())["games"]
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit, match="same seeds"):
        m5_report.main(["--dir", str(tmp_path), "--n", "2"])
