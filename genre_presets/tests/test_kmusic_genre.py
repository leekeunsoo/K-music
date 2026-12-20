"""CPU 전용 시험. 실행: python3 -m unittest discover -s genre_presets/tests -v"""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import kmusic_genre as kg  # noqa: E402

SAMPLE = open(os.path.join(os.path.dirname(HERE), "examples", "sample_lyrics.txt"), encoding="utf-8").read()
TOK = os.environ.get("KMUSIC_TOKENIZER_DIR")
GENRES = ["trot_ballad_male", "trot_ballad_female", "folk_7080", "pop_ballad", "blues_trot"]


class PresetTests(unittest.TestCase):
    def test_all_five_genres_present(self):
        self.assertEqual(sorted(kg.list_presets()), sorted(GENRES))

    def test_every_genre_and_gender_builds(self):
        for pid in GENRES:
            p = kg.load_preset(pid)
            for g in p["allowed_genders"]:
                plan = kg.build_plan(pid, SAMPLE, gender=g, tokenizer_dir=TOK)
                self.assertEqual(len(plan["runs"]), len(p["seeds"]))
                r = plan["runs"][0]
                self.assertIn(r["keyscale"], kg.VALID_KEYSCALES)
                self.assertIn(r["timesignature"], kg.VALID_TIME_SIGNATURES)
                for t in plan["token_check"]:
                    self.assertLessEqual(t["tokens"], t["budget"], f"{pid}/{g}")
                json.dumps(plan, ensure_ascii=False)

    def test_trot_gender_locked(self):
        with self.assertRaises(kg.PresetError):
            kg.build_plan("trot_ballad_male", SAMPLE, gender="female")
        with self.assertRaises(kg.PresetError):
            kg.build_plan("trot_ballad_female", SAMPLE, gender="male")

    def test_gender_changes_caption(self):
        m = kg.build_plan("pop_ballad", SAMPLE, gender="male")["runs"][0]["caption"]
        f = kg.build_plan("pop_ballad", SAMPLE, gender="female")["runs"][0]["caption"]
        self.assertIn("male solo", m)
        self.assertIn("female solo", f)
        self.assertNotIn("female", m)

    def test_caption_has_no_metadata(self):
        # 튜토리얼 권장: BPM·조성은 캡션이 아니라 메타 파라미터로
        for pid in GENRES:
            cap = kg.build_caption(kg.load_preset(pid), kg.load_preset(pid)["default_gender"])
            self.assertNotRegex(cap.lower(), r"\bbpm\b|\bmajor\b|\bminor\b")

    def test_lyrics_parentheses_and_tags(self):
        out, warn = kg.process_lyrics(SAMPLE, kg.load_preset("trot_ballad_male"))
        self.assertNotIn("(", out)
        self.assertIn("보고 싶다 보고 싶다", out)
        self.assertIn("[Verse 1 - low energy]", out)
        self.assertIn("[Chorus - powerful]", out)
        self.assertIn("[Final Chorus - explosive]", out)
        self.assertIn("[Intro]", out)
        self.assertTrue(any("괄호 제거" in w for w in warn))

    def test_existing_modifier_kept(self):
        out, _ = kg.process_lyrics("[Chorus - whispered]\n가나다라마", kg.load_preset("pop_ballad"))
        self.assertIn("[Chorus - whispered]", out)

    def test_cover_requires_src_and_drops_genre_meta(self):
        with self.assertRaises(kg.PresetError):
            kg.build_plan("trot_ballad_male", SAMPLE, task="cover")
        r = kg.build_plan("trot_ballad_male", SAMPLE, task="cover", src_audio="x.wav", duration=220)["runs"][0]
        self.assertIsNone(r["bpm"])
        self.assertEqual(r["keyscale"], "")
        self.assertEqual(r["cover_noise_strength"], 0.0)
        self.assertEqual(r["audio_cover_strength"], 0.6)
        self.assertEqual(r["duration"], 220.0)
        self.assertFalse(r["thinking"])
        self.assertEqual(r["inference_steps"], 32)

    def test_k01_recipe_for_male_trot(self):
        # 사용자 전달 K01 설정: 76 BPM / A minor / 4/4 / seed 518244 / XL SFT + LM 4B / steps 50 / CFG 4.5 / shift 1 / ODE
        plan = kg.build_plan("trot_ballad_male", SAMPLE)
        r = plan["runs"][0]
        self.assertEqual((r["bpm"], r["keyscale"], r["timesignature"], r["seed"]), (76, "A minor", "4", 518244))
        self.assertEqual((r["inference_steps"], r["guidance_scale"], r["shift"], r["infer_method"]), (50, 4.5, 1.0, "ode"))
        self.assertTrue(r["thinking"])
        self.assertFalse(r["use_cot_caption"])
        self.assertEqual(plan["model"], "acestep-v15-xl-sft")
        self.assertEqual(plan["lm_model"], "acestep-5Hz-lm-4B")

    def test_all_presets_are_independent_candidates(self):
        for pid in GENRES:
            self.assertEqual(kg.load_preset(pid)["status"], "independent_candidate")

    def test_blues_trot_user_direction(self):
        cap = kg.build_caption(kg.load_preset("blues_trot"), "male").lower()
        for w in ("shuffle", "deep round bass", "blues guitar", "saxophone", "solo vocalist", "no choir",
                  "no high pitched ringing tone"):
            self.assertIn(w, cap)
        self.assertNotIn("organ", cap)

    def test_invalid_meta_rejected(self):
        with self.assertRaises(kg.PresetError):
            kg.build_plan("folk_7080", SAMPLE, keyscale="H major")
        with self.assertRaises(kg.PresetError):
            kg.build_plan("folk_7080", SAMPLE, bpm=400)
        with self.assertRaises(kg.PresetError):
            kg.build_plan("folk_7080", SAMPLE, duration=5)

    def test_params_match_acestep_fields(self):
        # ACE-Step 1.5 (커밋 2e59c9d) GenerationParams 필드명만 사용
        fields = {
            "task_type", "caption", "lyrics", "vocal_language", "bpm", "keyscale", "timesignature",
            "duration", "inference_steps", "guidance_scale", "shift", "infer_method", "thinking",
            "use_cot_caption", "use_cot_metas", "use_cot_language", "normalization_db", "seed",
            "src_audio", "reference_audio", "audio_cover_strength", "cover_noise_strength",
        }
        for task, kw in (("text2music", {}), ("cover", {"src_audio": "a.wav", "reference_audio": "r.wav"})):
            r = kg.build_plan("blues_trot", SAMPLE, task=task, **kw)["runs"][0]
            self.assertTrue(set(r) <= fields, set(r) - fields)

    def test_qc_compare(self):
        k01 = {"drone_frac_of_voiced": 0.0, "vib_extent_cents": 38, "flat_note_frac": 0.32,
               "nasal_250_vs_1k_db": 0.5, "breath_hf_peak_rel_db_med": -3.0, "presence_vs_body_db": -2.2}
        rows = kg.compare_qc("trot_ballad_male", k01)
        self.assertTrue(all(r["status"] == "범위 안" for r in rows))
        k04_v1 = dict(k01, vib_extent_cents=18, nasal_250_vs_1k_db=13.1, presence_vs_body_db=-8.4)
        st = {r["metric"]: r["status"] for r in kg.compare_qc("trot_ballad_male", k04_v1)}
        self.assertEqual(st["vib_extent_cents"], "낮음")
        self.assertEqual(st["nasal_250_vs_1k_db"], "높음")

    def test_run_refuses_non_workspace_path(self):
        plan = kg.build_plan("folk_7080", SAMPLE)
        with self.assertRaises(kg.PresetError):
            kg.run_plan(plan, "/tmp/out")


FAKE_ACESTEP = {
    "acestep/__init__.py": "",
    "acestep/handler.py": (
        "class AceStepHandler:\n"
        "    def initialize_service(self, **kw):\n"
        "        LOAD.append(('dit', kw['config_path']))\n"
        "        return 'ok', True\n"
        "from acestep.state import LOAD\n"
    ),
    "acestep/state.py": "LOAD = []\nGEN = []\n",
    "acestep/model_downloader.py": "def get_checkpoints_dir():\n    return '/ckpt'\n",
    "acestep/llm_inference.py": (
        "from acestep.state import LOAD\n"
        "class LLMHandler:\n"
        "    def initialize(self, **kw):\n"
        "        LOAD.append(('lm', kw['lm_model_path'], kw['backend']))\n"
        "        return ('vllm 없음', False) if kw['backend'] == 'vllm' else ('ok', True)\n"
    ),
    "acestep/inference.py": (
        "import os\n"
        "from acestep.state import GEN\n"
        "class GenerationParams:\n"
        "    def __init__(self, **kw): self.__dict__.update(kw)\n"
        "class GenerationConfig:\n"
        "    def __init__(self, **kw): self.__dict__.update(kw)\n"
        "class R:\n"
        "    def __init__(self, a, ok): self.audios, self.success, self.status_message = a, ok, ''\n"
        "def generate_music(dit, llm, params, config, save_dir):\n"
        "    GEN.append((params.caption[:20], params.seed, llm is not None))\n"
        "    if 'folk' in save_dir: raise RuntimeError('일부러 실패')\n"
        "    p = os.path.join(save_dir, 'out.wav'); open(p, 'wb').write(b'RIFF')\n"
        "    return R([{'path': p}], True)\n"
    ),
}


class BatchRunWithFakeEngineTests(unittest.TestCase):
    """GPU 없이 가짜 acestep 모듈로 일괄 실행 흐름만 확인 (생성 품질과 무관)."""

    def test_batch_loads_models_once_continues_on_failure_and_resumes(self):
        import importlib
        import shutil
        import tempfile
        try:
            os.makedirs("/workspace", exist_ok=True)
            out = tempfile.mkdtemp(prefix="kmusic-test-", dir="/workspace")
        except OSError:
            self.skipTest("/workspace를 만들 수 없음")
        root = tempfile.mkdtemp()
        for rel, body in FAKE_ACESTEP.items():
            os.makedirs(os.path.join(root, os.path.dirname(rel)), exist_ok=True)
            with open(os.path.join(root, rel), "w", encoding="utf-8") as f:
                f.write(body)
        cwd = os.getcwd()
        os.chdir(root)
        try:
            for m in [m for m in sys.modules if m == "acestep" or m.startswith("acestep.")]:
                del sys.modules[m]
            ex = os.path.join(os.path.dirname(HERE), "examples")
            with open(os.path.join(ex, "batch_cand02.json"), encoding="utf-8") as f:
                batch = json.load(f)
            plans = kg.build_batch(batch, ex)
            self.assertEqual(sum(len(p["runs"]) for p in plans), 7)
            self.assertEqual({p["preset"] for p in plans}, set(GENRES))
            log = kg.run_plans(plans, out)
            state = importlib.import_module("acestep.state")
            self.assertEqual(state.LOAD, [("dit", "acestep-v15-xl-sft"),
                                          ("lm", "acestep-5Hz-lm-4B", "vllm"),
                                          ("lm", "acestep-5Hz-lm-4B", "pt")])
            self.assertEqual(len(state.GEN), 7)
            self.assertTrue(all(g[2] for g in state.GEN))  # LM 전달됨
            bad = [r["run"] for r in log if not r["ok"]]
            self.assertEqual(bad, ["folk_7080-male-518244"])
            self.assertEqual(len(json.load(open(os.path.join(out, "run_log.json"), encoding="utf-8"))), 7)
            # 재실행: 성공한 6곡은 건너뛰고 실패한 1곡만 다시 시도
            log2 = kg.run_plans(plans, out)
            self.assertEqual(sum(1 for r in log2 if r.get("skipped")), 6)
            self.assertEqual(len(state.GEN), 8)
        finally:
            os.chdir(cwd)
            for m in [m for m in sys.modules if m == "acestep" or m.startswith("acestep.")]:
                del sys.modules[m]
            sys.path[:] = [p for p in sys.path if p != root]
            shutil.rmtree(out, ignore_errors=True)
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
