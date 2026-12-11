# Abalone: uppskatta ålder utifrån storlek och vikt

Denna ML-modell går ut på att se om vi kan uppskatta en abalones(öronsnäckas) ålder utifrån kön, storlek och vikt.

En abalones ålder bestäms genom att räkna ringarna i skalet. Varje ring motsvarar ett år och sedan läggs 1,5 år till. En abalone med 10 ringar är alltså 11,5 år gammal.

Projektet tränar en Random Forest på Abalone dataset och kör modellen via ett Flask API med JWT inloggning.


## Dataset

[UCI Abalone](https://archive.ics.uci.edu/dataset/1/abalone): 4 177 abaloner från Tasmanien (Nash m.fl., 1994). En rad är en abalone. Åldern är antal ringar + 1,5 år.


## Modeller

| | Ringmodell | Sannolikhetsmodell |
|---|---|---|
| Typ | `RandomForestRegressor` | `RandomForestClassifier` |
| Förutsäger | Antal ringar | Sannolikhet för minst 10 ringar |
| Resultat på testdata | MAE 1,45, RMSE 2,09, R² 0,59 | Accuracy 0,80 |

Båda modellerna använder sex features: `Sex`, `Length`, `Height`, `Whole_weight`, `Shucked_weight` och `Shell_weight`. Förbehandlingen (OneHotEncoder för kön, StandardScaler för måtten) ligger i samma pipeline som modellen.

## Installation

### Med pixi

```bash
git clone https://github.com/JonerSvensson/abalone-age-prediction.git
cd abalone-age-prediction
pixi install
```

### Med pip

Kräver Python 3.15.

```bash
git clone https://github.com/JonerSvensson/abalone-age-prediction.git
cd abalone-age-prediction
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` innehåller det som API:t behöver. För att köra notebooken använd pixi.

## Köra

```bash
pixi run api
pixi run lab
```

Med pip: `python app.py`

## Endpoints

| Metod | Endpoint | Inloggning | Beskrivning |
|---|---|---|---|
| POST | `/login` | Nej | Logga in och få en token |
| GET | `/health` | Nej | Kontrollera att servern är igång |
| GET | `/model-info` | Nej | Features, enheter, modelltyper och testresultat |
| POST | `/predict` | Ja | Förutsäg ålder för en abalone |
| POST | `/predict/batch` | Ja | Förutsäg ålder för upp till 100 abaloner |

### Indata

| Fält | Typ | Beskrivning |
|---|---|---|
| `Sex` | string | `M` (hane), `F` (hona) eller `I` (ung, kön går inte att avgöra) |
| `Length` | int/float | Längsta mått på skalet, mm |
| `Height` | int/float | Höjd med kött i skalet, mm |
| `Whole_weight` | int/float | Hela abalonen, gram |
| `Shucked_weight` | int/float | Köttet, gram |
| `Shell_weight` | int/float | Skalet efter torkning, gram |


### Logga in

Testanvändare: `jonas`/`password` och `sten`/`pass123`. Token gäller i en timme.

`POST /login`

```json
{
	"username": "jonas",
	"password": "password"
}
```
Svar:

```json
{
	"expires_in_hours": 1,
	"token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
}
```

### Förutsäg en abalone

`POST /predict` med headern `Authorization: Bearer <token>`

```json
{
	"Sex": "F",
	"Length": 110,
	"Height": 30,
	"Whole_weight": 180,
	"Shucked_weight": 75,
	"Shell_weight": 55
}
```
Svar:

```json
{
	"age": 11.7,
	"probability_min_10_rings": 0.49,
	"rings": 10.2
}
```

- `rings`: förutsagt antal ringar
- `age`: ålder i år (ringar + 1,5)
- `probability_min_10_rings`: sannolikheten att abalonen har minst 10 ringar

### Batch

`POST /predict/batch` med headern `Authorization: Bearer <token>`

```json
[
	{
		"Sex": "F",
		"Length": 110,
		"Height": 30,
		"Whole_weight": 180,
		"Shucked_weight": 75,
		"Shell_weight": 55
	},
	{
		"Sex": "I",
		"Length": 60,
		"Height": 15,
		"Whole_weight": 30,
		"Shucked_weight": 12,
		"Shell_weight": 9
	}
]
```
Svar:

```json
{
  "predictions": [
    {
      "age": 11.7,
      "probability_min_10_rings": 0.49,
      "rings": 10.2
    },
    {
      "age": 8.0,
      "probability_min_10_rings": 0.0,
      "rings": 6.5
    },
    {
      "age": 18.7,
      "probability_min_10_rings": 0.99,
      "rings": 17.2
    }
  ]
}
```

### Felhantering

| Status | När |
|---|---|
| 400 | Ogiltig indata: inte JSON, saknade fält, ogiltigt kön, text i stället för tal, värde ≤ 0, tom eller för stor batch |
| 401 | Fel användarnamn eller lösenord, saknad, ogiltig eller utgången token |

```json
{
	"error": "Sex must be M, F or I"
}
```