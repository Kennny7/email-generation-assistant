import os
import json
import pytest


class TestDataLoadingIntegrity:
    """
    Validates that all input data files:
    - Exist at expected locations
    - Load without JSON errors
    - Conform to expected schema
    - Maintain referential integrity between datasets
    """

    @classmethod
    def setup_class(cls):
        """Initialize file paths relative to project root."""
        cls.project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        cls.data_dir = os.path.join(cls.project_root, "data")

        cls.test_scenarios_path = os.path.join(cls.data_dir, "test_scenarios.json")
        cls.reference_emails_path = os.path.join(cls.data_dir, "human_reference_emails.json")

    # ---------- FILE EXISTENCE ----------

    def test_data_files_exist(self):
        assert os.path.exists(self.test_scenarios_path), \
            f"Missing file: {self.test_scenarios_path}"

        assert os.path.exists(self.reference_emails_path), \
            f"Missing file: {self.reference_emails_path}"

    # ---------- JSON LOADING ----------

    def test_json_files_load_successfully(self):
        try:
            with open(self.test_scenarios_path, "r", encoding="utf-8") as f:
                scenarios = json.load(f)

            with open(self.reference_emails_path, "r", encoding="utf-8") as f:
                references = json.load(f)

        except json.JSONDecodeError as e:
            pytest.fail(f"JSON decoding failed: {e}")

        assert isinstance(scenarios, list), "test_scenarios.json must contain a list"
        assert isinstance(references, list), "human_reference_emails.json must contain a list"

    # ---------- SCHEMA VALIDATION ----------

    def test_scenario_schema(self):
        with open(self.test_scenarios_path, "r", encoding="utf-8") as f:
            scenarios = json.load(f)

        required_keys = {"id", "intent", "facts", "tone"}

        for scenario in scenarios:
            assert required_keys.issubset(scenario.keys()), \
                f"Scenario missing required keys: {scenario}"

            assert isinstance(scenario["id"], int), "Scenario id must be int"
            assert isinstance(scenario["intent"], str), "Intent must be string"
            assert isinstance(scenario["facts"], list), "Facts must be a list"
            assert all(isinstance(f, str) for f in scenario["facts"]), \
                "Each fact must be a string"
            assert isinstance(scenario["tone"], str), "Tone must be string"

    def test_reference_email_schema(self):
        with open(self.reference_emails_path, "r", encoding="utf-8") as f:
            references = json.load(f)

        required_keys = {"id", "subject", "body"}

        for ref in references:
            assert required_keys.issubset(ref.keys()), \
                f"Reference email missing required keys: {ref}"

            assert isinstance(ref["id"], int), "Reference id must be int"
            assert isinstance(ref["subject"], str), "Subject must be string"
            assert isinstance(ref["body"], str), "Body must be string"

    # ---------- REFERENTIAL INTEGRITY ----------

    def test_id_alignment_between_files(self):
        with open(self.test_scenarios_path, "r", encoding="utf-8") as f:
            scenarios = json.load(f)

        with open(self.reference_emails_path, "r", encoding="utf-8") as f:
            references = json.load(f)

        scenario_ids = {s["id"] for s in scenarios}
        reference_ids = {r["id"] for r in references}

        assert scenario_ids == reference_ids, \
            f"Mismatch between scenario IDs and reference IDs.\nScenarios: {scenario_ids}\nReferences: {reference_ids}"

    # ---------- EXPECTED COUNT ----------

    def test_expected_number_of_entries(self):
        with open(self.test_scenarios_path, "r", encoding="utf-8") as f:
            scenarios = json.load(f)

        with open(self.reference_emails_path, "r", encoding="utf-8") as f:
            references = json.load(f)

        assert len(scenarios) == 10, f"Expected 10 scenarios, found {len(scenarios)}"
        assert len(references) == 10, f"Expected 10 reference emails, found {len(references)}"