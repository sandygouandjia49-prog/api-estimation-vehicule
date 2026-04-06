# main.py  –  API FastAPI  –  Estimation du prix de reprise
# =============================================================

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pickle, numpy as np, uvicorn
from datetime import datetime
from fastapi.responses import FileResponse

# -------------------------------------------------------------
# Schémas de requête
# -------------------------------------------------------------

class SimplePredictionRequest(BaseModel):
    annee_veh: int = Field(..., example=2019, ge=1990, le=2025)

class AdvancedPredictionRequest(BaseModel):
    annee_veh:   int   = Field(..., example=2019, ge=1990, le=2025)
    kilometrage: float = Field(..., example=45000, ge=0)

class PremiumPredictionRequest(BaseModel):
    annee_veh:   int   = Field(..., example=2019, ge=1990, le=2025)
    kilometrage: float = Field(..., example=45000, ge=0)
    marque:      str   = Field(..., example="PEUGEOT")
    modele:      str   = Field(..., example="208")
    combustible: str   = Field(..., example="Thermique - Essence")
    mois_facture: int  = Field(default=None, example=6, ge=1, le=12,
                               description="Mois de la vente (1-12). Si non renseigné, mois courant.")

# -------------------------------------------------------------
# Application
# -------------------------------------------------------------

app = FastAPI(
    title="🚗 API Estimation Prix Véhicule",
    description=(
        "Prédiction du prix de reprise d'un véhicule.\n\n"
        "**3 niveaux :**\n"
        "- `/predict/simple` — année uniquement\n"
        "- `/predict/advanced` — année + kilométrage\n"
        "- `/predict/premium` — Random Forest avec toutes les variables (R²=0.77)"
    ),
    version="2.0.0"
)

# -------------------------------------------------------------
# Chargement des modèles
# -------------------------------------------------------------

try:
    model_simple = pickle.load(open("model_simple.pkl", "rb"))
except Exception as e:
    raise RuntimeError(f"Impossible de charger model_simple.pkl : {e}")

try:
    model_multi = pickle.load(open("model_multi.pkl", "rb"))
except Exception as e:
    raise RuntimeError(f"Impossible de charger model_multi.pkl : {e}")

try:
    bundle         = pickle.load(open("model_premium.pkl", "rb"))
    model_premium  = bundle["model"]
    le_marque      = bundle["le_marque"]
    le_combustible = bundle["le_combustible"]
    le_modele      = bundle["le_modele"]
    top_modeles    = bundle["top_modeles"]
except Exception as e:
    raise RuntimeError(f"Impossible de charger model_premium.pkl : {e}")

# -------------------------------------------------------------
# Endpoints
# -------------------------------------------------------------

@app.get("/ui", tags=["Info"])
def ui():
    return FileResponse("index.html")

@app.get("/", tags=["Info"])
def root():
    return {
        "message": "API Estimation Prix Véhicule v2.0 🚗",
        "docs":    "/docs"
    }

@app.get("/marques", tags=["Info"])
def get_marques():
    """Retourne la liste des marques disponibles pour le modèle premium."""
    return {"marques": sorted(list(le_marque.classes_))}

@app.get("/modeles", tags=["Info"])
def get_modeles():
    """Retourne la liste des modèles disponibles pour le modèle premium."""
    return {"modeles": sorted(top_modeles) + ["Autre"]}

@app.get("/combustibles", tags=["Info"])
def get_combustibles():
    """Retourne la liste des types de carburant disponibles."""
    return {"combustibles": sorted(list(le_combustible.classes_))}


@app.post("/predict/simple", tags=["Prédictions"])
def predict_simple(request: SimplePredictionRequest):
    """Modèle simple — année uniquement (régression linéaire, R²≈0.38)."""
    X = np.array([[request.annee_veh]])
    try:
        prediction = float(model_simple.predict(X)[0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"model": "simple", "input": request.dict(),
            "predicted_price": round(prediction, 2), "r2": 0.382}


@app.post("/predict/advanced", tags=["Prédictions"])
def predict_advanced(request: AdvancedPredictionRequest):
    """Modèle avancé — année + kilométrage (régression linéaire, R²≈0.38)."""
    X = np.array([[request.annee_veh, request.kilometrage]])
    try:
        prediction = float(model_multi.predict(X)[0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"model": "advanced", "input": request.dict(),
            "predicted_price": round(prediction, 2), "r2": 0.383}


@app.post("/predict/premium", tags=["Prédictions"])
def predict_premium(request: PremiumPredictionRequest):
    """
    Modèle premium — Random Forest avec toutes les variables (R²≈0.77).
    Variables : année, kilométrage, mois, marque, modèle, carburant.
    """
    # Mois courant si non fourni
    mois = request.mois_facture if request.mois_facture else datetime.now().month

    # Encodage marque
    try:
        marque_enc = le_marque.transform([request.marque.upper()])[0]
    except ValueError:
        raise HTTPException(status_code=422,
            detail=f"Marque inconnue : '{request.marque}'. "
                   f"Consultez /marques pour la liste complète.")

    # Encodage combustible
    try:
        combustible_enc = le_combustible.transform([request.combustible])[0]
    except ValueError:
        raise HTTPException(status_code=422,
            detail=f"Carburant inconnu : '{request.combustible}'. "
                   f"Consultez /combustibles pour la liste complète.")

    # Encodage modèle (si inconnu → "Autre")
    modele_clean = request.modele if request.modele in top_modeles else "Autre"
    try:
        modele_enc = le_modele.transform([modele_clean])[0]
    except ValueError:
        modele_enc = le_modele.transform(["Autre"])[0]

    X = np.array([[request.annee_veh, request.kilometrage, mois,
                   marque_enc, modele_enc, combustible_enc]])
    try:
        prediction = float(model_premium.predict(X)[0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {
        "model":           "premium",
        "input":           {**request.dict(), "mois_facture": mois, "modele_utilise": modele_clean},
        "predicted_price": round(prediction, 2),
        "r2":              0.771
    }


# -------------------------------------------------------------
# Lancement
# -------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
