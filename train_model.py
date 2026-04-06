# train_model.py  –  Version améliorée avec toutes les variables
# =============================================================
# Variables utilisées :
#   annee_veh     → extrait de premiere_immat
#   kilometrage   → kilométrage du véhicule
#   marque        → marque du véhicule
#   modele        → modèle (top 50, reste = "Autre")
#   combustible   → type de carburant
#   mois_facture  → mois de la transaction (saisonnalité)
# =============================================================

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

from sklearn.linear_model       import LinearRegression
from sklearn.ensemble           import RandomForestRegressor
from sklearn.model_selection    import train_test_split
from sklearn.metrics            import mean_squared_error, r2_score
from sklearn.preprocessing      import LabelEncoder

# -------------------------------------------------------------
# 1. Chargement
# -------------------------------------------------------------
df = pd.read_csv("vente_vehicule_2026.csv")

# -------------------------------------------------------------
# 2. Feature engineering
# -------------------------------------------------------------
df["annee_veh"]    = pd.to_datetime(df["premiere_immat"], errors="coerce").dt.year
df["mois_facture"] = pd.to_datetime(df["date_facture"],   errors="coerce").dt.month

# Nettoyage des lignes essentielles
df = df.dropna(subset=["annee_veh", "kilometrage", "montant_total",
                        "marque", "combustible", "mois_facture"])

df["annee_veh"]    = df["annee_veh"].astype(int)
df["kilometrage"]  = df["kilometrage"].astype(float)
df["mois_facture"] = df["mois_facture"].astype(int)

# Suppression des prix aberrants (outliers)
q_low  = df["montant_total"].quantile(0.01)
q_high = df["montant_total"].quantile(0.99)
df = df[(df["montant_total"] >= q_low) & (df["montant_total"] <= q_high)]
print(f"Après suppression outliers : {df.shape[0]} lignes")

# Gestion du modèle : top 50 → le reste = "Autre"
top_modeles = df["modele"].value_counts().nlargest(50).index
df["modele_clean"] = df["modele"].apply(lambda x: x if x in top_modeles else "Autre")
df["modele_clean"] = df["modele_clean"].fillna("Autre")

print(f"Modèles distincts après regroupement : {df['modele_clean'].nunique()}")

# -------------------------------------------------------------
# 3. Encodage des variables catégorielles
# -------------------------------------------------------------
le_marque      = LabelEncoder()
le_combustible = LabelEncoder()
le_modele      = LabelEncoder()

df["marque_enc"]      = le_marque.fit_transform(df["marque"])
df["combustible_enc"] = le_combustible.fit_transform(df["combustible"])
df["modele_enc"]      = le_modele.fit_transform(df["modele_clean"])

y = df["montant_total"]

# -------------------------------------------------------------
# 4. Modèle SIMPLE  — régression linéaire sur annee_veh
# -------------------------------------------------------------
X_simple = df[["annee_veh"]]
Xtr, Xte, ytr, yte = train_test_split(X_simple, y, test_size=0.2, random_state=42)
m_simple = LinearRegression().fit(Xtr, ytr)
r2_s = r2_score(yte, m_simple.predict(Xte))
print(f"\n[Simple]   R² = {r2_s:.4f}")

with open("model_simple.pkl", "wb") as f:
    pickle.dump(m_simple, f)

# -------------------------------------------------------------
# 5. Modèle AVANCÉ  — régression linéaire annee_veh + kilometrage
# -------------------------------------------------------------
X_multi = df[["annee_veh", "kilometrage"]]
Xtr, Xte, ytr, yte = train_test_split(X_multi, y, test_size=0.2, random_state=42)
m_multi = LinearRegression().fit(Xtr, ytr)
r2_a = r2_score(yte, m_multi.predict(Xte))
print(f"[Avancé]   R² = {r2_a:.4f}")

with open("model_multi.pkl", "wb") as f:
    pickle.dump(m_multi, f)

# -------------------------------------------------------------
# 6. Modèle PREMIUM  — Random Forest avec toutes les variables
# -------------------------------------------------------------
X_premium = df[["annee_veh", "kilometrage", "mois_facture",
                 "marque_enc", "modele_enc", "combustible_enc"]]

Xtr, Xte, ytr, yte = train_test_split(X_premium, y, test_size=0.2, random_state=42)

m_premium = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)
m_premium.fit(Xtr, ytr)

y_pred = m_premium.predict(Xte)
r2_p   = r2_score(yte, y_pred)
mse_p  = mean_squared_error(yte, y_pred)
print(f"[Premium]  R² = {r2_p:.4f}  |  RMSE = {np.sqrt(mse_p):.0f} €")

# Importance des variables
feat_names  = ["Année", "Kilométrage", "Mois", "Marque", "Modèle", "Carburant"]
importances = m_premium.feature_importances_
print("\nImportance des variables :")
for name, imp in sorted(zip(feat_names, importances), key=lambda x: -x[1]):
    print(f"  {name:15s} : {imp*100:.1f}%")

with open("model_premium.pkl", "wb") as f:
    pickle.dump({
        "model":          m_premium,
        "le_marque":      le_marque,
        "le_combustible": le_combustible,
        "le_modele":      le_modele,
        "top_modeles":    list(top_modeles)
    }, f)

# -------------------------------------------------------------
# 7. Graphique comparatif des R²
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4))
models = ["Simple\n(Année)", "Avancé\n(Année+Km)", "Premium\n(Random Forest)"]
scores = [r2_s, r2_a, r2_p]
colors = ["#444", "#888", "#e8c840"]
bars   = ax.bar(models, scores, color=colors, width=0.5)
ax.set_ylim(0, 1)
ax.set_ylabel("Score R²")
ax.set_title("Comparaison des modèles")
ax.axhline(0.5, color="red", linestyle="--", alpha=0.4, label="Seuil R²=0.5")
for bar, score in zip(bars, scores):
    ax.text(bar.get_x() + bar.get_width()/2, score + 0.01,
            f"{score:.3f}", ha="center", fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig("comparaison_modeles.png", dpi=120)
print("\n→ comparaison_modeles.png sauvegardé")

print("\n✅ Tous les modèles entraînés et sauvegardés !")
print(f"   Simple  : R²={r2_s:.3f}")
print(f"   Avancé  : R²={r2_a:.3f}")
print(f"   Premium : R²={r2_p:.3f}  ← Random Forest avec toutes les variables")
