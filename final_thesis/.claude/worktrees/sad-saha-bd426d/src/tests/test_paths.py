from weibo_thesis.paths import project_paths


def test_project_paths_points_to_expected_locations():
    paths = project_paths()
    assert paths.raw_csv.name == "weibo_ai_cleaned.csv"
    assert paths.output_dir.as_posix().endswith("output/analysis")
    assert paths.literature_dir.as_posix().endswith("参考文献/codex")
    assert paths.thesis_dir.name == "论文"