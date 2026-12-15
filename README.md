# Doggo Pro

Unitree A1 w MuJoCo. Model ACT prowadzi robota do zielonego znacznika i omija skrzynię na podstawie obrazu z dwóch kamer i położeń przegubów.

## Instalacja

Zainstaluj Git i [uv](https://docs.astral.sh/uv/getting-started/installation/). Środowisko z repozytorium jest przeznaczone dla Windows i Linuksa x86-64. Do treningu na GPU potrzebna jest karta NVIDIA ze sterownikiem zgodnym z CUDA 13.0.

```sh
git clone --branch main https://github.com/Madghos/doggo-pro.git
cd doggo-pro
uv python install 3.12
uv sync --locked --no-install-project
uv pip install --no-deps "accelerate==1.15.0"
```

Dalsze polecenia uruchamiaj z katalogu głównego projektu. Na Linuksie w razie problemów z instalacją `evdev` dodaj `--no-install-package evdev` do `uv sync`. Podgląd sceny otwiera `uv run --no-sync python -m dog_sim.viewer`.

## Wczytanie modelu

Pobierz [gotowy model omijający przeszkody](https://huggingface.co/gasiorofficial/act-a1-obstacle-v4-ft) z Hugging Face.

```sh
uv run --no-sync hf download gasiorofficial/act-a1-obstacle-v4-ft --local-dir outputs/models/act-a1-obstacle-v4-ft
```

Jeśli pobranie wymaga logowania, użyj `uv run --no-sync hf auth login`. Własny model wczytasz, podając skryptowi ewaluacji katalog `pretrained_model` z checkpointu. Przy przenoszeniu modelu między komputerami skopiuj katalog w całości.

## Nagrywanie demonstracji eksperta

Sterownik ekspercki sam prowadzi robota. Pierwsze polecenie generuje zbiór tras bez przeszkody, drugie zbiór do treningu omijania skrzyni. Zbiory zapisują się w `outputs/datasets/`.

```sh
uv run --no-sync python -m dog_sim.record_auto --dataset.repo_id=local/a1-egocentric --dataset.root=outputs/datasets/a1-egocentric --dataset.no_stamp=true --dataset.push_to_hub=false --dataset.num_episodes=60 --dataset.single_task="Walk to point B" --dataset.video=false --dataset.fps=30 --dataset.episode_time_s=20 --diverse_routes=true --egocentric_overhead=true --seed=42
uv run --no-sync python -m dog_sim.record_auto --dataset.repo_id=local/a1-obstacle --dataset.root=outputs/datasets/a1-obstacle --dataset.no_stamp=true --dataset.push_to_hub=false --dataset.num_episodes=120 --dataset.single_task="Walk to point B" --dataset.video=false --dataset.fps=30 --dataset.episode_time_s=20 --obstacles=true --seed=42
```

Na krótką próbę zmniejsz `--dataset.num_episodes`. Przy ponownym nagrywaniu podaj nowy katalog w `--dataset.root`. Liczbę zapisanych epizodów sprawdzisz w logu lub w `meta/info.json` zbioru.

## Trening ACT

Na Windows włącz tryb deweloperski lub uruchom PowerShell jako administrator. LeRobot potrzebuje uprawnień do utworzenia dowiązania `checkpoints/last`.

Pierwsze polecenie trenuje model bazowy od zera. Drugie dostraja go na zbiorze z przeszkodą.

```sh
uv run --no-sync lerobot-train --dataset.repo_id=local/a1-egocentric --dataset.root=outputs/datasets/a1-egocentric --policy.type=act --policy.device=cuda --policy.chunk_size=30 --policy.n_action_steps=3 --policy.push_to_hub=false --output_dir=outputs/train/act-a1-egocentric --job_name=act-a1-egocentric --batch_size=8 --steps=30000 --save_freq=5000 --num_workers=0 --seed=1000
uv run --no-sync lerobot-train --dataset.repo_id=local/a1-obstacle --dataset.root=outputs/datasets/a1-obstacle --policy.path=./outputs/train/act-a1-egocentric/checkpoints/030000/pretrained_model --policy.device=cuda --policy.push_to_hub=false --output_dir=outputs/train/act-a1-obstacle --job_name=act-a1-obstacle --batch_size=8 --steps=30000 --save_freq=5000 --num_workers=0 --seed=1000
```

Do krótkiego testu ustaw `--steps=2 --save_freq=2 --batch_size=1` i użyj checkpointu `000002`. Do próby na CPU ustaw `--policy.device=cpu`. Gotowy model znajdziesz w `outputs/train/<nazwa>/checkpoints/<krok>/pretrained_model`.

## Ewaluacja w MuJoCo

Polecenia uruchamiają przejazd ze skrzynią przy użyciu modelu pobranego z Hugging Face. Żeby ocenić własny trening, podstaw ścieżkę do swojego `pretrained_model`.

Windows (PowerShell)

```powershell
.\script_windows\4-eval.ps1 outputs/models/act-a1-obstacle-v4-ft --device=cpu --robot.egocentric_overhead=true --robot.goal_x=2.2 --robot.obstacle_x=1.1 --robot.obstacle_y=-0.14 --duration=30
```

Linux (Bash)

```bash
bash scripts/4-eval.sh outputs/models/act-a1-obstacle-v4-ft --device=cpu --robot.egocentric_overhead=true --robot.goal_x=2.2 --robot.obstacle_x=1.1 --robot.obstacle_y=-0.14 --duration=30
```

Zmień `--robot.obstacle_y` na `0.14`, żeby sprawdzić drugie położenie skrzyni. Ustaw `--device=cuda`, jeśli CPU nie utrzymuje 30 Hz. Aby wyłączyć okno podglądu, dodaj `--robot.park_viewer=false`. Na Linuksie bez sesji graficznej nagrywanie i ewaluacja z kamerami wymagają renderowania poza ekranem, np. `export MUJOCO_GL=egl` przy obsłudze EGL.

Log `Goal result` pokazuje wynik `PASS` lub `MISS`. Zaliczenie próby wymaga postoju przez co najmniej 1,5 s w promieniu 0,12 m od celu oraz przejścia bez wyjścia ze strefy po pierwszym wejściu, bez upadku i bez kolizji.
