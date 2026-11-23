# Genominers

## Daten aus den ZIP-Dateien entpacken

Beide Archive müssen vom **Stammverzeichnis des Repositories** aus entpackt werden. Dadurch entstehen bzw. werden aktualisiert:

- `data/`
- `precursor-genome/`

Damit alle denselben Datenstand erhalten, löscht der folgende Ablauf zuerst die bestehenden Zielordner und entpackt die ZIP-Dateien anschließend neu.

### macOS / Linux

```bash
cd /Pfad/zum/Repository/Genominers

rm -rf data precursor-genome __MACOSX
unzip -q data.zip -d .
unzip -q precursor-genome.zip -d .
```

Der letzte Schritt entfernt die macOS-Metadaten, falls sie erzeugt wurden:

```bash
rm -rf __MACOSX
```

### Windows (PowerShell)

```powershell
cd C:\Pfad\zum\Repository\Genominers

Remove-Item -Recurse -Force data, precursor-genome, __MACOSX -ErrorAction SilentlyContinue
Expand-Archive -Force data.zip .
Expand-Archive -Force precursor-genome.zip .
```

## Erwartete Ordnerstruktur

Nach dem Entpacken sollten mindestens diese Pfade vorhanden sein:

```text
Genominers/
├── data/
├── precursor-genome/
├── data.zip
└── precursor-genome.zip
```
