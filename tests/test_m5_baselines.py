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
