# Просторовий аналіз посух у Миколаївській області (2000-2025)

Аналіз посушливих років у Миколаївській області за 2000-2025 роки на основі відкритих даних (NASA POWER та geoBoundaries) з розбивкою по районах.

## Структура репозиторію

- `scripts/`
  - `1_fetch_data.py` — завантаження меж області й районів, побудова сітки точок, отримання помісячних даних NASA POWER (2000-2025)
  - `2_calculate_drought.py` — розрахунок індексу SPEI-3, вологості ґрунту та підсумкових таблиць
  - `3_visualize.py` — побудова графіка, карт і GIF-анімації
  - `plot_grid.py` — окрема візуалізація сітки точок (`outputs/maps/grid_preview.png`)
- `data/raw/` — адмінмежі (`mykolaiv_oblast.geojson`, `mykolaiv_raions.geojson`) і сітка точок (`grid_points.csv`)
- `data/processed/` — помісячні кліматичні дані, індекси та агреговані таблиці (`yearly_drought_summary.csv`, `point_year_drought.csv`, `spatial_drought_frequency.csv`)
- `outputs/charts/` — графік динаміки `drought_timeline.png`
- `outputs/maps/` — карти `top_drought_years_grid.png`, `drought_risk_raions.png`, `grid_preview.png`
- `outputs/animations/` — GIF-анімація `mykolaiv_drought_2000_2025.gif`
- `deliverables/`
  - `presentation.html` — презентація на 4 слайди (з інтерактивною GIF-анімацією)
  - `methodology.html` — опис методики розрахунків
  - `prompts.txt` — нотатки/журнал промтів

## Вимоги та встановлення

Потрібен **Python 3.10+** (бажано через віртуальне середовище).

### 1. Клонування та створення середовища

```bash
git clone https://github.com/tallchildvi/mykolaiv-drought-analysis.git
cd mykolaiv-drought-analysis
python -m venv .venv
```

Активація середовища:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Windows (CMD):**
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

### 2. Встановлення залежностей

```bash
pip install -r requirements.txt
```

Якщо на вашій системі виникнуть помилки зі встановленням `weasyprint`, `rasterio`, `python-pptx` або `reportlab`, для запуску всіх скриптів із `scripts/` достатньо встановити лише необхідні пакети:

```bash
pip install numpy pandas scipy matplotlib geopandas shapely requests Pillow
```

## Як запустити все з нуля

Усі команди потрібно запускати **з кореневої папки репозиторію** через `python -m scripts.<назва>`.

### Крок 1. Завантаження даних (опціонально)

У репозиторії вже збережені завантажені дані в `data/raw/` і `data/processed/`. Якщо потрібно завантажити дані NASA POWER заново (потрібен інтернет, API-ключ не потрібен):

```bash
python -m scripts.1_fetch_data
```

Якщо файли в `data/raw/` уже існують, скрипт не завантажує межі й сітку повторно, а одразу тягне кліматичні дані для 16 унікальних клітинок MERRA-2 і перезаписує `data/processed/mykolaiv_monthly_climate.csv`. Щоб перестворити й межі або сітку, спочатку видаліть відповідні файли з `data/raw/`.

### Крок 2. Розрахунок індексів посухи

```bash
python -m scripts.2_calculate_drought
```

Скрипт читає `data/processed/mykolaiv_monthly_climate.csv`, зберігає оновлені таблиці в `data/processed/` і виводить у консоль топ-8 найпосушливіших років.

### Крок 3. Побудова графіків, карт і GIF

```bash
python -m scripts.3_visualize
```

Скрипт зберігає готові файли у:
- `outputs/charts/drought_timeline.png`
- `outputs/maps/top_drought_years_grid.png`
- `outputs/maps/drought_risk_raions.png`
- `outputs/animations/mykolaiv_drought_2000_2025.gif`

### Додатково: карта сітки точок

```bash
python -m scripts.plot_grid
```

Зберігає `outputs/maps/grid_preview.png`. Скрипт викликає `plt.show()`, тому після перегляду закрийте вікно графіка, щоб команда завершилася.

## Перегляд і експорт презентації та методики

Файли в `deliverables/` використовують відносні шляхи (`../outputs/...`), тому не переносьте їх з папки `deliverables/`.

- **Презентація:** відкрийте `deliverables/presentation.html` у браузері. GIF-анімація на 2-му слайді програється в браузері (у PDF відображається лише перший кадр, 2000 рік).
  Щоб зберегти презентацію в PDF (Chrome): `Ctrl+P` -> «Зберегти як PDF» -> Поля: `Немає` -> увімкнути `Фонова графіка`.
- **Методика:** відкрийте `deliverables/methodology.html` у браузері -> `Ctrl+P` -> «Зберегти як PDF» -> вимкнути `Верхні та нижні колонтитули`.

## Коротко про дані

- **Клімат і ґрунт:** [NASA POWER API](https://power.larc.nasa.gov/) (`temporal/monthly/point`, спільнота `AG`, реаналіз MERRA-2, 2000-2025).
- **Адмінмежі:** [geoBoundaries](https://www.geoboundaries.org/) (UKR, ADM1 та ADM2 — 19 районів у межах до 2020 року).