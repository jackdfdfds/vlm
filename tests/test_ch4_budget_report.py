"""CPU-only regression tests for the five-budget pilot."""
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest

from experiments.ch4 import budget_report as br


def sample(i):
    # Two images have opposite changes at R20 within each pair, and the
    # other has an always-correct and an always-wrong question.
    correct = ("10010", "01111", "11111", "00000", "01011", "10001")[i]
    dataset = ("ChartQA", "VQAv2", "TabMWP")[i // 2]
    task = ("trend", "read", "scene", "scene", "complex", "read")[i]
    gold = "8:00 9:05 10:20" if i == 4 else "private_gold"
    lanes = {}
    for name, hit in zip(br.LABELS, correct):
        lanes[name] = dict(tokens=[1234567, int(hit)] + [3] * 8 + [5], eos=True,
                           text=gold if hit == "1" else "private_miss",
                           added=0 if name == "F" else 2)
    return dict(index=i, seed=42+i, image_id=f"private_image{i//2}", dataset=dataset,
                image_sha256=f"{i//2:064x}", question=f"private_question{i}", answer=gold,
                answers=[gold]*10 if dataset == "VQAv2" else [], task=task,
                answer_form="ordered_values" if i == 4 else "short_text",
                layout="private_layout", history=[1234567, i], limit=12, short_answer=True,
                visual=256, anchors=20, pages=59, results=lanes, source="private_source",
                k_by_label=dict(R083=6, R20=13, R30=20, R50=32, F=59))


class AnswerTest(unittest.TestCase):
    def test_unclosed_format_does_not_change_primary(self):
        item = dict(sample(0), short_answer=False, limit=11)
        for text, eos, present, matches in [
                ("reason\nFinal Answer: private_gold", True, True, True),
                ("reason\nFinal Answer: private_gold", False, False, False),
                ("reason\nFinal Answer: other", True, True, False),
                ("Final Answer: x\nFinal Answer: private_gold", True, False, False),
                ("reason private_gold", True, False, False)]:
            lane = dict(item["results"]["F"], text=text, eos=eos)
            result = br._lane(item, lane, "F")
            self.assertFalse(result["correct"])
            self.assertEqual(result["unclosed_final"], present)
            self.assertEqual(result["unclosed_correct"], matches)

    def test_short_and_reasoning(self):
        self.assertEqual(br.extract_answer("yes.", True), "yes")
        self.assertEqual(br.extract_answer("yes.", False), "")
        self.assertEqual(br.extract_answer("scratch</think>\nFinal Answer: $\\boxed{12}$.", False), "12")
        self.assertEqual(br.extract_answer("<think>yes", True), "")
        self.assertEqual(br.extract_answer("Final answer: yes\nFinal answer: no", True), "")

    def test_markdown_answer_and_abbreviation(self):
        for text in ("**Final Answer:** 42", "**Final Answer: 42**", "**Final Answer**: 42.",
                     "Final Answer: **42.**", "**Final Answer:** $\\boxed{42}$."):
            with self.subTest(text=text):
                self.assertEqual(br.extract_answer(text, True), "42")
                self.assertEqual(br.extract_answer("scratch</think>\n" + text, False), "42")
        for text in ("U.S.", "**U.S.**", "**Final Answer: U.S.**", "Final Answer: U.S.."):
            self.assertEqual(br.extract_answer(text, True), "U.S.")
        self.assertEqual(br.extract_answer("**Final Answer:** 0.5%.", True), "0.5%")
        self.assertEqual(br.extract_answer("**Final Answer:** 42\n**Final Answer: 43**", True), "")
        self.assertNotEqual(br.extract_answer("**Final Answer:** 42 or 43", True), "42")

    def test_whole_answer(self):
        for pred, gold, ok in (("12", "112", False), ("12 is right", "12", False),
                               ("−1,223.00", "-1223", True), ("1,2", "12", False),
                               ("1.5\\%", "1.50 %", True), ("1.5%", "1.5", False),
                               ("1.50001", "1.5", False), ("-1", "1", False)):
            with self.subTest(pred=pred):
                self.assertEqual(br.normalized_match(pred, gold, "numeric_or_year"), ok)
        self.assertTrue(br.normalized_match("New \n YORK", "New York", "short_text"))
        for pred in ("8:00", "8:00 9:5", "9:05 8:00", "8:00, 9:05", "800 905"):
            self.assertFalse(br.normalized_match(pred, "8:00 9:05", "ordered_values"))
        self.assertTrue(br.normalized_match("8:00  9:05", "8:00 9:05", "ordered_values"))

    def test_vqa_consensus(self):
        for n, expected in enumerate((0., .3, .6, .9, 1.)):
            self.assertAlmostEqual(br.consensus("2", ["Two"] * n + ["12"] * (10-n)), expected)
        self.assertEqual(br.consensus("", ["the"] * 10), 0)
        with self.assertRaises(ValueError):
            br.consensus("two", ["2"] * 9)


class BudgetReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)/"raw"
        self.folder.mkdir()
        self.out = self.folder.parent/"public.json"
        for i in range(6):
            self.write(sample(i))

    def write(self, item):
        (self.folder/f"{item['index']:03d}.json").write_text(json.dumps(item), encoding="utf-8")

    def test_question_only_rule(self):
        labels = ["R30", "R20", "R083", "R083", "R50", "R50"]
        for i, question in enumerate(["Read the title.", "Is the line declining?",
                                      "What color?", "How many ducks?",
                                      "List the dates.", "What is the sum of values?"]):
            self.assertEqual(br.question_budget(question), labels[i])
            self.write(dict(sample(i), question=question))
        data = br.report(self.folder, 6)
        auto = data["question_routing"]
        self.assertEqual(auto["different_budgets"]["images"], 1)
        self.assertEqual(auto["matches_manual"], 3)
        totals = auto["overall"]["totals"]
        self.assertEqual(totals["Rule"]["k_sum"], totals["Swapped"]["k_sum"])
        self.assertEqual([r["question_label"] for r in data["records"]], labels)
        self.assertEqual(data["records"][0]["rule_label"], "R20")

    def test_blind_mix_and_replica(self):
        from experiments.ch4.budget_pilot import RAW_KEYS
        data = br.report(self.folder, 6)
        route = data["routing"]
        mix = route["question_blind_mix"]
        t = data["totals"]
        p = mix["high_probability"]
        for field in ("correct", "k_sum"):
            expected = (1-p)*t[mix["low"]][field] + p*t[mix["high"]][field]
            self.assertAlmostEqual(expected, mix["expected_"+field])
        self.assertEqual(mix["expected_k_sum"], route["overall"]["totals"]["Rule"]["k_sum"])

        other = self.folder.parent/"replica"
        other.mkdir()
        for base in (0, 16, 32, 48):
            for i in range(base, base+4):
                row = dict(sample(i % 6), index=i, seed=42+i, model="Qwen3-VL-4B-Thinking",
                           pytorch="v1", gpu="primary", transformers="demo", peak_bytes=100,
                           elapsed_s=1, k=6, short_answer=False, grouped_sdpa=True, limit=8192,
                           pack_sha256=br.PILOT_PACK)
                for lane in row["results"].values():
                    lane["text"] = "</think>" + lane["text"]
                self.write(row)
                copy = {k: row[k] for k in RAW_KEYS}
                copy.update(grouped_sdpa=True, gpu="replica", pytorch="v2")
                if i == 49:
                    copy["results"]["F"].update(text="</think>wrong")
                    copy["results"]["F"]["tokens"][2] += 5
                path = other/f"{i:03d}.json"
                path.write_text(json.dumps(copy), encoding="utf8")
        stats = br.replica_summary(self.folder, other)
        self.assertEqual(stats["lanes"]["F"]["identical_token_sequences"], 15)
        self.assertEqual(stats["lanes"]["F"]["correctness_disagreements"], 1)
        copy["history"] = [42]
        path.write_text(json.dumps(copy), encoding="utf8")
        with self.assertRaises(ValueError):
            br.replica_summary(self.folder, other)

    def test_public_report_and_pairs(self):
        br.main(["--raw", str(self.folder), "--count", "6", "--out", str(self.out)])
        text = self.out.read_text(encoding="utf-8")
        self.assertNotIn("private_", text)
        self.assertNotIn("1234567", text)
        self.assertNotIn("image_sha256", text)
        report = json.loads(text)
        self.assertEqual(report["protocol"]["images"], 3)
        low = report["totals"]["R083"]
        self.assertEqual((low["correct"], low["k_sum"], low["tokens"]), (3, 36, 66))
        self.assertEqual((low["vqa_n"], low["vqa_consensus_pct"]), (2, 50))
        self.assertEqual(low["added_per_1000_inputs"], 200.)
        self.assertEqual((low["reached_refresh"], low["differs_from_full"]), (6, 3))
        self.assertEqual(report["totals"]["F"]["reached_refresh"], 0)
        self.assertEqual(report["by_task"]["read"]["F"]["n"], 2)
        self.assertEqual(report["by_dataset"]["TabMWP"]["F"]["correct"], 2)
        diff = report["comparisons"]["R20_minus_R083"]
        self.assertEqual((diff["wins"], diff["losses"], diff["ties"]), (2, 2, 2))
        self.assertEqual(diff["ci95_pp"], [0., 0.])
        self.assertEqual(diff["assignment_sensitive_images"], 2)
        self.assertAlmostEqual(diff["hindsight_vs_random_assignment_pp"], 100*2/6)
        opp = report["opportunity"]
        self.assertEqual((opp["all_wrong"], opp["all_correct"], opp["nonmonotone"]), (1, 1, 3))
        self.assertEqual(opp["first_correct"]["R20"], 2)

    def test_manual_rule_against_per_image_swap(self):
        row = sample(4)
        row["results"]["R50"]["added"] = 8
        self.write(row)
        report = br.report(self.folder, 6)
        route = report["routing"]
        self.assertEqual(route["rule_by_task"], dict(scene="R083", trend="R20", read="R30", complex="R50"))
        self.assertEqual([r["rule_minus_swapped"] for r in report["records"]], [0, 0, 0, 0, 1, 0])
        for i in (0, 2, 4):
            pair = report["records"][i:i+2]
            self.assertEqual([r["rule_label"] for r in pair], [r["swapped_label"] for r in pair[::-1]])
        for key, n, k, hits in (("overall", 6, 97, 3), ("different_budgets", 4, 85, 2)):
            with self.subTest(key=key):
                group = route[key]
                original = group["totals"]["Rule"]
                swap = group["totals"]["Swapped"]
                self.assertEqual((original["k_sum"], swap["k_sum"]), (k, k))
                self.assertEqual((original["k_peak"], swap["k_peak"]), (32, 32))
                self.assertEqual((original["correct"], swap["correct"]), (hits, hits-1))
                self.assertEqual((original["added"], swap["added"]), (n*2+6, n*2))
                diff = group["comparison"]
                self.assertEqual((diff["wins"], diff["losses"], diff["ties"]), (1, 0, n-1))
                self.assertEqual(diff["ci95_pp"], [0., 50.])
                self.assertAlmostEqual(diff["delta_vs_random_assignment_pp"], 50/n)
        self.assertAlmostEqual(report["totals"]["R20"]["macro_dataset_pct"], 50.)
        self.assertAlmostEqual(report["totals"]["R30"]["macro_task_pct"], 25.)
        self.assertAlmostEqual(report["totals"]["R30"]["accuracy_pct"], 100/3)

    def test_exchange_improves_both_questions_and_empty_subset(self):
        # The two question gains must add, not cancel, in the assignment comparison.
        for i, label in ((0, "R20"), (1, "R30")):
            row = sample(i)
            row["results"][label]["text"] = row["answer"]
            row["results"]["R20" if i else "R30"]["text"] = "miss"
            self.write(row)
        route = br.report(self.folder, 6)["routing"]
        diff = route["different_budgets"]["comparison"]
        self.assertEqual((diff["wins"], diff["assignment_sensitive_images"]), (3, 2))
        self.assertEqual(diff["hindsight_vs_random_assignment_pp"], 37.5)
        for i in (4, 5):
            self.write(dict(sample(i), task=("read", "complex")[i-4]))
        diff = br.report(self.folder, 6)["routing"]["different_budgets"]["comparison"]
        self.assertEqual((diff["wins"], diff["losses"]), (2, 1))
        for i in range(6):
            self.write(dict(sample(i), task="read"))
        route = br.report(self.folder, 6)["routing"]
        self.assertEqual(route["overall"]["comparison"]["delta_pp"], 0.)
        self.assertIsNone(route["different_budgets"]["comparison"])

    def write_pilot(self, count, pack):
        for i in range(count):
            row = dict(sample(i%2), index=i, seed=42+i, image_id=f"private_image{i//2}",
                       image_sha256=f"{i//2:064x}", pack_sha256=pack)
            for label, lane in row["results"].items():
                hit = dict(R083=i//2 in (0, 6, 9, 15), R20=i%2 == 0,
                           R30=i%2 == 1, R50=i%2 == 1, F=True)[label]
                lane.update(text=row["answer"] if hit else "miss")
            self.write(row)

    def test_annotation_sensitivity_keeps_original_assignments(self):
        self.write_pilot(64, br.PILOT_PACK)
        result = br.report(self.folder, 64)
        self.assertEqual(len(result["records"]), 64)
        self.assertEqual(result["totals"]["R083"]["correct"], 8)
        audit = result["annotation_sensitivity"]
        self.assertEqual(audit["flagged_indices"], [1, 12, 19, 31])
        self.assertNotIn("private_", json.dumps(audit, allow_nan=False))
        partial = audit["drop_questions"]
        self.assertEqual((partial["images"], partial["questions"]), (32, 60))
        self.assertNotIn("comparisons", partial)
        t = partial["totals"]
        self.assertEqual(t["R083"]["correct"], 4)
        self.assertEqual((t["Rule"]["correct"], t["Swapped"]["correct"]), (60, 0))
        self.assertEqual((t["Rule"]["k_sum"], t["Swapped"]["k_sum"]), (983, 997))
        paired = audit["drop_images"]
        self.assertEqual((paired["images"], paired["questions"]), (28, 56))
        t = paired["totals"]
        self.assertEqual(t["R083"]["correct"], 0)
        self.assertEqual((t["Rule"]["k_sum"], t["Swapped"]["k_sum"]), (924, 924))
        self.assertEqual(t["R50"]["ci95_pct"], [50., 50.])
        self.assertEqual(paired["comparisons"]["Rule_minus_Swapped"]["ci95_pp"], [100., 100.])
        self.assertEqual(paired["comparisons"]["R30_minus_F"]["ci95_pp"], [-50., -50.])

    def test_first_turn_counts_images_and_table_subtypes(self):
        self.write_pilot(64, br.PILOT_PACK)
        for i in range(64):
            item = json.loads((self.folder/f"{i:03d}.json").read_text())
            item["layout"] = "No" if i >= 50 else "Yes"
            if i >= 48:
                item["dataset"] = "TabMWP"
                item["answer_form"] = "ordered_values" if i % 2 else "short_text"
            self.write(item)
        result = br.report(self.folder, 64)
        self.assertEqual(result["first_turn_no_images"], {"TabMWP": 7})
        self.assertEqual(result["table_subtypes"]["transcription"]["R30"]["correct"], 8)
        self.assertEqual(result["table_subtypes"]["single"]["R30"]["correct"], 0)
        self.assertEqual(result["routing"]["minus_fixed_R30"]["delta_pp"], 50.)

    def test_annotation_sensitivity_only_for_exact_pilot(self):
        self.write_pilot(6, br.PILOT_PACK)
        self.assertNotIn("annotation_sensitivity", br.report(self.folder, 6))
        self.write_pilot(64, "f"*64)
        self.assertNotIn("annotation_sensitivity", br.report(self.folder, 64))
        self.write_pilot(2, br.PILOT_PACK)
        with self.assertRaisesRegex(ValueError, "Mixed generation"):
            br.report(self.folder, 64)

    def test_pooled_bound_matches_exhaustive_assignment(self):
        # Give the last pair a different number of pages and make q4 Full-only.
        for i in (4, 5):
            row = sample(i)
            row.update(visual=128, pages=27, k_by_label=dict(R083=3, R20=7, R30=10, R50=16, F=27))
            if i == 4:
                for name in br.RATES:
                    row["results"][name]["text"] = "miss"
            self.write(row)
        report = br.report(self.folder, 6)
        records = report["records"]
        options = [[(r["k_by_label"][k], r["results"][k]["correct"]) for k in br.LABELS]
                   for r in records]
        outcomes = [(sum(costs), sum(hits)) for costs, hits in
                    (zip(*choice) for choice in product(*options))]
        for name, bound in report["opportunity"]["hindsight_at_most_k"].items():
            cap = report["totals"][name]["k_sum"]
            optimum = max((hits, -cost) for cost, hits in outcomes if cost <= cap)
            self.assertEqual((bound["correct"], -bound["used"]), optimum)

    def test_censor_unfinished_outputs(self):
        row = sample(2)
        lane = row["results"]["F"]
        lane["tokens"].append(4)
        lane["eos"] = False
        self.write(row)
        vqa = br.report(self.folder, 6)["by_dataset"]["VQAv2"]["F"]
        self.assertEqual((vqa["correct"], vqa["truncated"], vqa["vqa_consensus_pct"]), (0, 1, 0.))

    def test_single_token_before_eos(self):
        row = sample(2)
        for lane in row["results"].values():
            lane.update(tokens=[1234567, 5], added=0)
        self.write(row)
        result = br.report(self.folder, 6)["by_dataset"]["VQAv2"]
        self.assertEqual(result["F"]["single_content_token"], 1)
        self.assertEqual(result["R20"]["reached_refresh"], 1)

    def test_reject_shard_errors(self):
        path = self.folder/"001.json"
        path.write_text('{"index":1,"index":1}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Repeated JSON"):
            br.report(self.folder, 6)
        path.rename(self.folder/"100.json")
        with self.assertRaisesRegex(ValueError, "Missing or extra"):
            br.report(self.folder, 6)
        with self.assertRaisesRegex(ValueError, "even"):
            br.report(self.folder, 5)

    def test_reject_mixed_protocol_and_mispaired_images(self):
        for k, val in (("short_answer", False), ("limit", 60), ("image_id", "bad"),
                       ("layout", "bad"), ("question", " PRIVATE_question0 "),
                       ("image_sha256", "a"*64), ("seed", -1), ("answers", ["wrong"])):
            self.write(dict(sample(1), **{k: val}))
            with self.subTest(field=k), self.assertRaises(ValueError):
                br.report(self.folder, 6)
        self.write(sample(1))
        self.write(dict(sample(2), image_sha256=sample(0)["image_sha256"]))
        with self.assertRaisesRegex(ValueError, "Repeated image"):
            br.report(self.folder, 6)

    def test_reject_bad_lane_metadata(self):
        for label, changes in (("F", {"added": 1}), ("R083", {"added": 97}),
                               ("R30", {"tokens": [3]*11}), ("R20", {"eos": False}),
                               ("R50", {"tokens": [1234567]*13})):
            row = sample(0)
            row["results"][label].update(changes)
            with self.subTest(label=label), self.assertRaises(ValueError):
                br._record(row, 0)
        row = sample(0)
        row["k_by_label"]["R083"] = 5
        with self.assertRaisesRegex(ValueError, "budget"):
            br._record(row, 0)
        row = sample(0)
        row["results"] = dict(reversed(list(row["results"].items())))
        with self.assertRaisesRegex(ValueError, "lane order"):
            br._record(row, 0)


if __name__ == "__main__":
    unittest.main()
