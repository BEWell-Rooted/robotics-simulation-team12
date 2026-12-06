## 10. 부록 — 명령, 파일 위치, 버전

### 명령
| 일 | 명령 |
| --- | --- |
| 수집 | `./vla_lab/collect_oracle.sh --task <T> --num-demos 50` |
| 변환·검증 | `./export_dataset.sh --output <시범 폴더> --format rby1 --validate` |
| 학습 | `./vla_lab/train_smolvla.sh --output_dir <폴더>` (25,000 step, batch 16, 학습 seed 1000) |
| 평가 (공식) | `./vla_lab/eval_smolvla.sh --policy-path <체크포인트> --output <폴더> --tasks <T>` |
| 판정 표 | `python tools/baseline_report.py --eval <평가 폴더> …` |
| 진단 | `python tools/diag_baseline.py --eval <평가 폴더> --oracle <시범 폴더> --fig reports/assets` |
| 탐침 비교 | `python tools/probe_report.py --root <폴더> --probes …`, 그림 `python tools/fig_probe.py …` |
| 변형 시범 수집 (후보 A) | `./run_python.sh vla_lab/scripts/collect_oracle_var.py --t4-pull 0.18 --task T4 --num-demos 50 --output <폴더>` |

### 파일 위치 (연구실 Precision PC)
| 내용 | 경로 |
| --- | --- |
| 시범 500개 | `/data1/team12_smolvla/datasets/vla_lab/` |
| 체크포인트 | `/data1/team12_smolvla/vla_lab_runs/smolvla_t1_t10/checkpoints/` (last md5 `ca768762…`) |
| 베이스라인 평가 기록 | `/data1/team12_smolvla/vla_lab_runs/eval_smolvla_t1_t10/` |
| 탐침 평가 기록 | `/data1/team12_smolvla/vla_lab_runs/probe_*/` |
| 실행 기록 | `team_project_smolvla/docs/log_1203.md`, `log_1204.md`, `log_1206.md`, `docs/run_logs/` |
| 선행연구 카드 | `team_project_smolvla/docs/survey.md` |
| 후보 카드 원문 | `team_project_smolvla/docs/candidates.md` |

### 버전
| 레포 | commit |
| --- | --- |
| lightwheel_rby1_transfer | `6e869d5` + 새 파일 1개 (`vla_lab/scripts/collect_oracle_var.py`, 기존 파일 수정 없음) |
| rby1-sim-isaac | `146bec3` |
| IsaacLab_RS | `e83a5d2` |
| lerobot | `0b067df` (v0.4.3) |

- 실행 환경: DGX Spark 3대 (GB10, aarch64), Isaac Sim 5.1.0, torch 2.9.0+cu130, Python 3.11.
