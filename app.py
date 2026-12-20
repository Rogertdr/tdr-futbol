# ============================================================
# Dashboard del Treball de Recerca
# "Intel·ligència artificial en el futbol: es pot predir el resultat d'un partit?"
# App de Streamlit. Al repositori de GitHub hi han d'haver:
#   app.py, requirements.txt, encert_per_temporada.csv i els 3 Excels
#   (Entrenament ... ACTUALITZAT.xlsx, Validacio ... .xlsx, Base de dades ... .xlsx)
# ============================================================
import glob, io, json, os, unicodedata, urllib.request
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from collections import defaultdict, deque
from scipy.stats import poisson
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import PoissonRegressor, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title="Predictor LaLiga · TdR", page_icon="⚽", layout="wide")

# ---------- Buscar els Excels pel nom ----------

def normalitza(text):
    # minúscules, sense accents, i espais/guions iguals que "_"
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    for c in " -.()":
        text = text.replace(c, "_")
    return text

def busca(paraula):
    # Troba l'Excel pel nom encara que tingui espais, accents o un "(1)" de Colab
    trobats = [f for f in glob.glob("*.xlsx") if normalitza(paraula) in normalitza(f)]
    if not trobats:
        raise FileNotFoundError(f"No trobo cap Excel amb '{paraula}' al nom. Torna a la cel·la 2. "
                                f"Excels que hi ha: {glob.glob('*.xlsx')}")
    # Si n'hi ha més d'un, fem servir el que posa ACTUALITZAT
    trobats.sort(key=lambda f: ("actualitzat" not in normalitza(f), f))
    # print(f"'{paraula}' -> {trobats[0]}")
    return trobats[0]


# ---------- Les 21 variables (codi de l'Annex 1) ----------
def punts(res):
    # punts (local, visitant) segons el resultat
    if res == "H": return 3, 0
    if res == "D": return 1, 1
    return 0, 3

def calcula_variables(partits):
    """Rep tots els partits en ordre i torna la mateixa taula amb les 21 variables.
    Els partits sense resultat (Res buit) reben variables però no actualitzen res."""
    partits = partits.reset_index(drop=True).copy()
    any_de = lambda t: int(t.split("/")[0])
    temps = sorted(partits["Temp"].unique(), key=any_de)
    ant = {t: (temps[i-1] if i > 0 else None) for i, t in enumerate(temps)}   # temporada anterior

    jugats = partits[partits["Res"].notna()]
    ptsL = np.select([jugats["Res"]=="H", jugats["Res"]=="D"], [3, 1], 0)
    ptsV = np.select([jugats["Res"]=="A", jugats["Res"]=="D"], [3, 1], 0)
    pts_casa = {t: g.groupby("EqL")["p"].sum() for t, g in jugats.assign(p=ptsL).groupby("Temp")}   # per DPA
    pts_fora = {t: g.groupby("EqV")["p"].sum() for t, g in jugats.assign(p=ptsV).groupby("Temp")}
    equips = {t: set(g["EqL"]) | set(g["EqV"]) for t, g in partits.groupby("Temp")}              # per AscL/AscV

    mitjana = lambda d: np.mean(d) if d else 0
    nova_cua = lambda: defaultdict(lambda: deque(maxlen=5))
    sortida = defaultdict(list)
    elo = {}
    # Aquests historials NO es reinicien cada temporada (DFCF5, DBX5, DBXP5)
    casa5, fora5, xuts5, xutsp5 = nova_cua(), nova_cua(), nova_cua(), nova_cua()
    temp = None

    for r in partits.itertuples():
        if r.Temp != temp:                       # comença una temporada nova
            temp, a = r.Temp, ant[r.Temp]
            for e in equips[temp]:
                if a is None or e not in equips[a]:
                    elo[e] = 1500                # ELO inicial (equip nou o ascendit)
                    if a is not None:            # un ascendit comença sense historial
                        for h in (casa5, fora5, xuts5, xutsp5): h.pop(e, None)
                else:
                    elo[e] = 1500 + 0.75 * (elo.get(e, 1500) - 1500)   # regressió a la mitjana
            pts, pj = defaultdict(int), defaultdict(int)
            forma5, gf5, gc5 = nova_cua(), nova_cua(), nova_cua()
            gf, gc = defaultdict(int), defaultdict(int)
            pj_c, pts_c, gf_c, gc_c = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
            pj_f, pts_f, gf_f, gc_f = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)

        L, V, a = r.EqL, r.EqV, ant[temp]
        # ---- variables ABANS del partit ----
        sortida["PL"].append(pts[L]);               sortida["PV"].append(pts[V])
        sortida["FL5"].append(sum(forma5[L]));      sortida["FV5"].append(sum(forma5[V]))
        sortida["GFL5"].append(mitjana(gf5[L]));    sortida["GFV5"].append(mitjana(gf5[V]))
        sortida["GCL5"].append(mitjana(gc5[L]));    sortida["GCV5"].append(mitjana(gc5[V]))
        sortida["PPL"].append(pts[L]/pj[L] if pj[L] else 0)
        sortida["PPV"].append(pts[V]/pj[V] if pj[V] else 0)
        if a is None:
            for k in ("DPA", "AscL", "AscV"): sortida[k].append(np.nan)
        else:
            sortida["DPA"].append(pts_casa[a].get(L, pts_casa[a].mean()) - pts_fora[a].get(V, pts_fora[a].mean()))
            sortida["AscL"].append(int(L not in equips[a]))
            sortida["AscV"].append(int(V not in equips[a]))
        eL, eV = elo.get(L, 1500), elo.get(V, 1500)
        sortida["DELO"].append(eL - eV)
        sortida["DFCF5"].append(sum(casa5[L]) - sum(fora5[V]))
        sortida["DBX5"].append(mitjana(xuts5[L]) - mitjana(xuts5[V]))
        sortida["DBXP5"].append(mitjana(xutsp5[L]) - mitjana(xutsp5[V]))
        sortida["DDGTemp"].append(((gf[L]-gc[L])/pj[L] if pj[L] else 0) - ((gf[V]-gc[V])/pj[V] if pj[V] else 0))
        sortida["DPPGCF"].append((pts_c[L]/pj_c[L] if pj_c[L] else 0) - (pts_f[V]/pj_f[V] if pj_f[V] else 0))
        sortida["DDGCF"].append(((gf_c[L]-gc_c[L])/pj_c[L] if pj_c[L] else 0) - ((gf_f[V]-gc_f[V])/pj_f[V] if pj_f[V] else 0))
        sortida["PJ"].append((pj[L] + pj[V]) / 2)

        if pd.isna(r.Res):          # partit encara no jugat: no actualitzem res
            continue
        # ---- actualitzem els historials DESPRÉS del partit ----
        pL, pV = punts(r.Res)
        gl, gv = r.GL, r.GV
        pts[L] += pL; pts[V] += pV; pj[L] += 1; pj[V] += 1
        forma5[L].append(pL); forma5[V].append(pV)
        gf5[L].append(gl); gf5[V].append(gv); gc5[L].append(gv); gc5[V].append(gl)
        gf[L] += gl; gc[L] += gv; gf[V] += gv; gc[V] += gl
        pj_c[L] += 1; pts_c[L] += pL; gf_c[L] += gl; gc_c[L] += gv
        pj_f[V] += 1; pts_f[V] += pV; gf_f[V] += gv; gc_f[V] += gl
        casa5[L].append(pL); fora5[V].append(pV)
        xuts5[L].append(r.XL - r.XV);    xuts5[V].append(r.XV - r.XL)
        xutsp5[L].append(r.XPL - r.XPV); xutsp5[V].append(r.XPV - r.XPL)
        esperat = 1 / (1 + 10 ** ((eV - (eL + 80)) / 400))      # ELO: K=20, avantatge local 80
        resultat = {"H": 1, "D": 0.5}.get(r.Res, 0)
        canvi = 20 * (resultat - esperat)
        elo[L], elo[V] = eL + canvi, eV - canvi

    for k, v in sortida.items():
        partits[k] = v
    return partits


# ---------- Baixar dades de la web ----------
URL_RESULTATS = "https://www.football-data.co.uk/mmz4281/2627/SP1.csv"
URL_PROPERS   = "https://www.football-data.co.uk/fixtures.csv"
URL_CALENDARI = "https://fixturedownload.com/feed/json/la-liga-2026"
TEMP_ACTUAL   = "2026/2027"

def baixa(url):
    peticio = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(peticio, timeout=30) as r:
        return r.read().decode("utf-8-sig", errors="replace")

# Columnes de football-data -> columnes dels Excels del TdR
COLUMNES = {"Date":"Data", "Time":"Hora", "HomeTeam":"EqL", "AwayTeam":"EqV",
            "FTHG":"GL", "FTAG":"GV", "FTR":"Res", "HTHG":"GDL", "HTAG":"GDV", "HTR":"ResD",
            "HS":"XL", "AS":"XV", "HST":"XPL", "AST":"XPV", "HF":"FL", "AF":"FV",
            "HC":"CL", "AC":"CV", "HY":"TGL", "AY":"TGV", "HR":"TVL", "AR":"TVV"}

def resultats_web():
    t = pd.read_csv(io.StringIO(baixa(URL_RESULTATS)))
    t = t.dropna(subset=["FTR"])[list(COLUMNES)].rename(columns=COLUMNES)
    t["Data"] = pd.to_datetime(t["Data"], dayfirst=True)
    t.insert(0, "Temp", TEMP_ACTUAL)
    return t[base.columns]

# Els noms del calendari són diferents ("Athletic Club", "Atlético de Madrid"...):
# els passem als noms dels Excels. L'ordre importa (p. ex. "Espanyol de Barcelona").
PARAULES_CLAU = [("espanyol","Espanol"), ("espanol","Espanol"), ("alaves","Alaves"),
    ("athletic","Ath Bilbao"), ("bilbao","Ath Bilbao"), ("atletico","Ath Madrid"), ("atl. madrid","Ath Madrid"),
    ("real madrid","Real Madrid"), ("sociedad","Sociedad"), ("betis","Betis"), ("rayo","Vallecano"),
    ("vallecano","Vallecano"), ("coruna","La Coruna"), ("deportivo","La Coruna"), ("racing","Santander"),
    ("santander","Santander"), ("barcelona","Barcelona"), ("celta","Celta"), ("elche","Elche"),
    ("getafe","Getafe"), ("levante","Levante"), ("malaga","Malaga"), ("osasuna","Osasuna"),
    ("sevilla","Sevilla"), ("valencia","Valencia"), ("villarreal","Villarreal"), ("mallorca","Mallorca"),
    ("girona","Girona"), ("oviedo","Oviedo"), ("palmas","Las Palmas"), ("leganes","Leganes"),
    ("valladolid","Valladolid"), ("cadiz","Cadiz"), ("granada","Granada"), ("almeria","Almeria"),
    ("eibar","Eibar"), ("huesca","Huesca"), ("sporting","Sp Gijon"), ("gijon","Sp Gijon")]

def nom_excel(nom):
    net = unicodedata.normalize("NFKD", str(nom)).encode("ascii", "ignore").decode().lower()
    for clau, equip in PARAULES_CLAU:
        if clau in net:
            return equip
    return nom

def calendari_web():
    c = pd.DataFrame(json.loads(baixa(URL_CALENDARI)))
    return pd.DataFrame({"Jornada": c["RoundNumber"].astype(int),
                         "Data": pd.to_datetime(c["DateUtc"], utc=True).dt.tz_convert("Europe/Madrid").dt.tz_localize(None),
                         "EqL": c["HomeTeam"].map(nom_excel), "EqV": c["AwayTeam"].map(nom_excel)})

def propers_web():
    # Pla B: football-data publica els partits dels propers dies (mateixos noms que els Excels)
    f = pd.read_csv(io.StringIO(baixa(URL_PROPERS)))
    f = f[f["Div"] == "SP1"]
    return pd.DataFrame({"Jornada": 0, "Data": pd.to_datetime(f["Date"] + " " + f["Time"], dayfirst=True),
                         "EqL": f["HomeTeam"], "EqV": f["AwayTeam"]})


# ============================================================
# 1) LLEGIR ELS EXCELS (només un cop: Streamlit ho guarda a la memòria cau)
# ============================================================
variables = ["PL","PV","FL5","FV5","GFL5","GFV5","GCL5","GCV5","PPL","PPV","DPA",
             "AscL","AscV","DELO","DFCF5","DBX5","DBXP5","DDGTemp","DPPGCF","DDGCF","PJ"]

# Model millorat del "període útil": només temporades des de la 2018/19,
# 3000 arbres i profunditat màxima 10. Les variables es calculen igualment
# amb tota la història; només canvien les files amb què s'entrena.
PRIMERA_TEMPORADA_UTIL = 2018

def model_millorat():
    return RandomForestClassifier(n_estimators=3000, max_depth=10, max_features="sqrt",
                                  random_state=42, n_jobs=-1)

def nou_random_forest():
    # Mateixos paràmetres que al Codi 2 del TdR
    return RandomForestClassifier(n_estimators=1000, max_depth=None, min_samples_leaf=1,
                                  max_features="sqrt", random_state=42, n_jobs=-1)

@st.cache_data(show_spinner="Llegint els Excels...")
def llegeix_excels():
    return (pd.read_excel(busca("Entrenament")), pd.read_excel(busca("Validacio")),
            pd.read_excel(busca("Base_de_dades")))

df, df_val, base = llegeix_excels()

# ============================================================
# 2) RESULTATS DEL TdR (validació amb la 2025/26, com a l'apartat de resultats)
# ============================================================
@st.cache_resource(show_spinner="Calculant els resultats del TdR (1-2 minuts)...")
def resultats_tdr():
    df_train = df[df["Temp"].str[:4].astype(int) < 2025]          # 2006/07 - 2024/25
    X_train, y_train = df_train[variables], df_train["Res"]
    X_val, y_val = df_val[variables], df_val["Res"]

    # Random Forest
    model_rf = nou_random_forest().fit(X_train, y_train)
    pred_rf = model_rf.predict(X_val)

    # Poisson: un model per als gols del local i un per als del visitant
    m_local = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1.0, max_iter=2000)).fit(X_train, df_train["GL"])
    m_visit = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1.0, max_iter=2000)).fit(X_train, df_train["GV"])
    pred_po = []
    for lL, lV in zip(m_local.predict(X_val), m_visit.predict(X_val)):
        pH = pD = pA = 0
        for gl in range(11):
            for gv in range(11):
                p = poisson.pmf(gl, lL) * poisson.pmf(gv, lV)
                if gl > gv: pH += p
                elif gl == gv: pD += p
                else: pA += p
        prob = {"H": pH, "D": pD, "A": pA}
        pred_po.append(max(prob, key=prob.get))
    pred_po = np.array(pred_po)

    # Regressió logística
    pred_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=5000)).fit(X_train, y_train).predict(X_val)

    models = {"Random Forest": pred_rf, "Poisson": pred_po, "Regressió logística": pred_lr}
    comparativa = pd.DataFrame([{"Model": n, "Encerts": int((p == y_val).sum()), "Errors": int((p != y_val).sum()),
                                 "Encert (%)": round(accuracy_score(y_val, p) * 100, 2)} for n, p in models.items()])
    matrius = {n: confusion_matrix(y_val, p, labels=["H","D","A"]) for n, p in models.items()}
    importancia = (pd.DataFrame({"Variable": variables, "Importància (%)": model_rf.feature_importances_ * 100})
                   .sort_values("Importància (%)", ascending=False).head(10))
    return comparativa, matrius, importancia, (y_val == "H").mean() * 100

@st.cache_data(show_spinner="Calculant l'encert del model millorat a la 2025/26...")
def encerts_millorat_2526():
    # Model millorat entrenat amb 2018/19 - 2024/25 i provat amb tota la 2025/26.
    # Aquesta temporada ja no canvia, així que només es calcula un cop.
    any_ = df["Temp"].str[:4].astype(int)
    tr = df[(any_ >= PRIMERA_TEMPORADA_UTIL) & (any_ < 2025)]
    pred = model_millorat().fit(tr[variables], tr["Res"]).predict(df_val[variables])
    return int((pred == df_val["Res"]).sum()), len(df_val)

@st.cache_data
def encert_per_temporada():
    # Validació acumulativa (Taula 6). Només depèn de temporades acabades, així que
    # el resultat ve calculat al fitxer encert_per_temporada.csv. Si no hi és, es calcula.
    if os.path.exists("encert_per_temporada.csv"):
        return pd.read_csv("encert_per_temporada.csv")
    d = df[df["Temp"] != "2026/2027"]
    temps = sorted(d["Temp"].unique(), key=lambda x: int(x.split("/")[0]))
    files_ = []
    for temp in temps[1:]:
        tr = d[d["Temp"].str[:4].astype(int) < int(temp[:4])]
        va = d[d["Temp"] == temp]
        pred = nou_random_forest().fit(tr[variables], tr["Res"]).predict(va[variables])
        files_.append({"Temporada": temp, "Random Forest (%)": accuracy_score(va["Res"], pred) * 100,
                       "Sempre local (%)": (va["Res"] == "H").mean() * 100})
    return pd.DataFrame(files_)

# ============================================================
# 3) RESULTATS NOUS DE LA WEB + MODEL FINAL (es refà cada 6 hores o amb el botó)
# ============================================================
@st.cache_resource(ttl=6 * 3600, show_spinner="Baixant resultats nous i entrenant el Random Forest...")
def actualitza():
    avisos = []
    excel_actual = df[df["Temp"] == TEMP_ACTUAL][base.columns]
    try:
        web = resultats_web()
        nous = web.merge(excel_actual[["EqL","EqV"]], on=["EqL","EqV"], how="left", indicator=True)
        nous = nous[nous["_merge"] == "left_only"].drop(columns="_merge").sort_values("Data", kind="stable")
        partits_actual = pd.concat([excel_actual, nous], ignore_index=True)
        avisos.append(f"✅ Resultats de football-data.co.uk: {len(web)} partits jugats a la 2026/27 ({len(nous)} de nous respecte l'Excel).")
    except Exception as e:
        partits_actual = excel_actual
        avisos.append(f"❌ No s'han pogut baixar els resultats ({type(e).__name__}). Faig servir només l'Excel.")

    historic = pd.concat([base, partits_actual], ignore_index=True)
    amb_vars = calcula_variables(historic)
    entrena = amb_vars[amb_vars["Temp"].str[:4].astype(int) >= PRIMERA_TEMPORADA_UTIL]   # 2018/19 fins avui
    model = model_millorat().fit(entrena[variables], entrena["Res"])
    equips = sorted(set(partits_actual["EqL"]) | set(partits_actual["EqV"]))
    avisos.append(f"✅ Random Forest entrenat amb {len(entrena)} partits (des de la 2018/19). Darrer partit jugat: {pd.to_datetime(historic['Data']).max():%d/%m/%Y}.")

    jugats = set(zip(partits_actual["EqL"], partits_actual["EqV"]))
    calendari = None
    try:
        cal = calendari_web()
        estranys = sorted((set(cal["EqL"]) | set(cal["EqV"])) - set(equips))
        if estranys:
            raise ValueError("noms d'equip no reconeguts: " + ", ".join(estranys))
        calendari = cal
        avisos.append("✅ Calendari de fixturedownload.com.")
    except Exception as e:
        avisos.append(f"⚠️ Calendari complet no disponible ({str(e)[:100]}).")
        try:
            cal = propers_web()
            avisos.append("✅ Faig servir els partits dels propers dies de football-data.co.uk.")
        except Exception:
            cal = pd.DataFrame([{"Jornada": 0, "Data": pd.NaT, "EqL": l, "EqV": v}
                                for l in equips for v in equips if l != v])
            avisos.append("⚠️ Sense calendari: mostro tots els enfrontaments que falten, sense jornada.")
    pendents = cal[[(l, v) not in jugats for l, v in zip(cal["EqL"], cal["EqV"])]]
    pendents = pendents.sort_values(["Jornada", "Data"]).reset_index(drop=True)
    return {"historic": historic, "amb_vars": amb_vars, "model": model, "equips": equips,
            "pendents": pendents, "calendari": calendari, "avisos": avisos}

# ============================================================
# 3b) PREDICCIONS DE LES JORNADES JA JUGADES (de manera justa)
#   Cada jornada es prediu amb un model entrenat NOMÉS amb els partits jugats
#   abans que comencés aquella jornada (com si ho haguéssim fet aquell dia).
#   Entrenar 3000 arbres per cada jornada triga uns segons, així que:
#   - es guarda a prediccions_passades.csv i només es calculen les jornades noves,
#   - una jornada ja calculada no canvia mai (el passat no es mou).
# ============================================================
FITXER_PASSADES = "prediccions_passades.csv"

def assigna_jornades(partits, calendari):
    # Si tenim el calendari, la jornada surt d'allà. Si no, l'estimem amb els partits
    # jugats abans (PJ): a la jornada N cada equip n'ha jugat N-1.
    jornada = np.ceil(partits["PJ"].astype(float)).astype(int) + 1
    if calendari is not None:
        mapa = {(l, v): j for l, v, j in zip(calendari["EqL"], calendari["EqV"], calendari["Jornada"])}
        jornada = [mapa.get((l, v), j) for l, v, j in zip(partits["EqL"], partits["EqV"], jornada)]
    return partits.assign(Jornada=jornada)

@st.cache_data(show_spinner="Calculant les prediccions de les jornades passades (pot trigar uns minuts la primera vegada)...")
def prediccions_passades(n_partits, _estat):
    av = _estat["amb_vars"].copy()
    av["Data"] = pd.to_datetime(av["Data"])
    jugats = assigna_jornades(av[(av["Temp"] == TEMP_ACTUAL) & av["Res"].notna()], _estat["calendari"])
    fets = pd.read_csv(FITXER_PASSADES) if os.path.exists(FITXER_PASSADES) else pd.DataFrame()
    ja = set(zip(fets["Local"], fets["Visitant"])) if len(fets) else set()
    noves = []
    for j in sorted(jugats["Jornada"].unique()):
        files_j = jugats[jugats["Jornada"] == j]
        falten = files_j[[(l, v) not in ja for l, v in zip(files_j["EqL"], files_j["EqV"])]]
        if len(falten) == 0:
            continue
        # Dia que comença la jornada. Només comptem els partits jugats prop dels que falten:
        # així un partit avançat o ajornat (jugat setmanes abans) no fa començar la jornada massa aviat.
        prop = files_j[files_j["Data"] >= falten["Data"].min() - pd.Timedelta(days=4)]
        inici = prop["Data"].min()
        entrena = av[(av["Temp"].str[:4].astype(int) >= PRIMERA_TEMPORADA_UTIL) & av["Res"].notna() & (av["Data"] < inici)]
        model = model_millorat().fit(entrena[variables], entrena["Res"])
        proba = model.predict_proba(falten[variables]); c = list(model.classes_)
        pred = model.predict(falten[variables])
        noves.append(pd.DataFrame({
            "Data": falten["Data"].dt.strftime("%Y-%m-%d").values, "Jornada": j,
            "Local": falten["EqL"].values, "Visitant": falten["EqV"].values,
            "Local (%)": (proba[:, c.index("H")] * 100).round(1), "Empat (%)": (proba[:, c.index("D")] * 100).round(1),
            "Visitant (%)": (proba[:, c.index("A")] * 100).round(1), "Predicció": pred,
            "Gols": [f"{int(a)}-{int(b)}" for a, b in zip(falten["GL"], falten["GV"])], "Resultat": falten["Res"].values,
            "Partits d'entrenament": len(entrena)}))
    if noves:
        fets = pd.concat([fets] + noves, ignore_index=True)
        try:
            fets.to_csv(FITXER_PASSADES, index=False)
        except OSError:
            pass
    fets["Encert"] = np.where(fets["Predicció"] == fets["Resultat"], "✅", "❌")
    return fets.sort_values(["Jornada", "Data"]).reset_index(drop=True)

def prediu(estat, llista_partits):
    """llista_partits = [(local, visitant), ...] -> taula amb les probabilitats"""
    nous = pd.DataFrame([{"Temp": TEMP_ACTUAL, "EqL": l, "EqV": v} for l, v in llista_partits])
    amb_vars = calcula_variables(pd.concat([estat["historic"], nous], ignore_index=True)).tail(len(nous))
    model = estat["model"]
    proba = model.predict_proba(amb_vars[variables])
    c = list(model.classes_)
    taula = pd.DataFrame({"Local": amb_vars["EqL"].values, "Visitant": amb_vars["EqV"].values,
                          "Local (%)": (proba[:, c.index("H")] * 100).round(1),
                          "Empat (%)": (proba[:, c.index("D")] * 100).round(1),
                          "Visitant (%)": (proba[:, c.index("A")] * 100).round(1)})
    taula["Predicció"] = model.predict(amb_vars[variables])
    o = np.sort(proba, axis=1)
    taula["Marge (pp)"] = ((o[:, -1] - o[:, -2]) * 100).round(1)
    return taula, amb_vars

# ============================================================
# 4) GRÀFICS
# ============================================================
BLAU, TARONJA, GRIS = "#2a6fdb", "#e8833a", "#888888"
NOMS = {"H": "Victòria local", "D": "Empat", "A": "Victòria visitant"}

def grafic_temporades(pt):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(pt["Temporada"], pt["Random Forest (%)"], marker="o", color=BLAU, lw=2.5, label="Random Forest")
    ax.plot(pt["Temporada"], pt["Sempre local (%)"], marker="s", color=TARONJA, lw=1.5, ls="--", label="Predir sempre victòria local")
    ax.axhline(100/3, color=GRIS, ls=":", lw=1.5, label="Atzar (33,3 %)")
    ax.set_ylabel("Encert (%)"); ax.set_ylim(25, 65); ax.tick_params(axis="x", rotation=60)
    ax.grid(axis="y", alpha=.3); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
    fig.tight_layout(); return fig

def grafic_models(comp):
    fig, ax = plt.subplots(figsize=(7, 4))
    b = ax.bar(comp["Model"], comp["Encert (%)"], color=[BLAU, TARONJA, "#3aa66b"])
    ax.bar_label(b, fmt="%.2f %%", padding=3); ax.axhline(100/3, color=GRIS, ls=":", lw=1.5, label="Atzar (33,3 %)")
    ax.set_ylim(0, 70); ax.set_ylabel("Encert (%)"); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
    fig.tight_layout(); return fig

def grafic_matrius(matrius):
    fig, eixos = plt.subplots(1, 3, figsize=(13, 4.2))
    et = ["Local", "Empat", "Visitant"]
    for ax, (nom, m) in zip(eixos, matrius.items()):
        ax.imshow(m, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=13, color="white" if m[i, j] > m.max()/2 else "black")
        ax.set_xticks(range(3), et); ax.set_yticks(range(3), et)
        ax.set_xlabel("Predicció"); ax.set_ylabel("Resultat real"); ax.set_title(nom)
    fig.tight_layout(); return fig

def grafic_importancia(imp):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    d = imp.iloc[::-1]
    b = ax.barh(d["Variable"], d["Importància (%)"], color=BLAU)
    ax.bar_label(b, fmt="%.2f %%", padding=3); ax.set_xlabel("Importància relativa (%)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); return fig

def mostra_partit(estat, local, visitant):
    taula, amb_vars = prediu(estat, [(local, visitant)])
    t = taula.iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Guanya {local}", f"{t['Local (%)']:.1f} %")
    c2.metric("Empat", f"{t['Empat (%)']:.1f} %")
    c3.metric(f"Guanya {visitant}", f"{t['Visitant (%)']:.1f} %")
    st.markdown(f"**Predicció: {NOMS[t['Predicció']]}** · marge de {t['Marge (pp)']} punts sobre la segona opció")
    with st.expander("Veure les 21 variables d'aquest partit"):
        st.dataframe(amb_vars[variables].round(2).T.rename(columns=lambda _: "Valor"))

# ============================================================
# 5) LA PÀGINA
# ============================================================
st.title("⚽ Es pot predir el resultat d'un partit?")

estat = actualitza()
comparativa, matrius, importancia, local_2526 = resultats_tdr()
per_temporada = encert_per_temporada()

st.caption("Treball de Recerca · Random Forest amb 21 variables, 3000 arbres, entrenat des de la 2018/19")

# ---------- Encert EN DIRECTE del model millorat ----------
# 2025/26 sencera + tots els partits jugats de la 2026/27 (cada jornada predita
# amb un model entrenat només amb el que s'havia jugat abans).
enc_2526, n_2526 = encerts_millorat_2526()
pas = prediccions_passades(int((estat["amb_vars"]["Temp"] == TEMP_ACTUAL).sum()), estat)
enc_2627 = int((pas["Encert"] == "✅").sum()) if len(pas) else 0
enc_tot, n_tot = enc_2526 + enc_2627, n_2526 + len(pas)
delta = None
if len(pas):
    # Darrera jornada jugada DE VERITAT: la que té el dia "central" més recent, comptant
    # només jornades amb almenys 5 partits jugats. Així els partits avançats o ajornats
    # d'una jornada (per exemple 2 partits de la jornada 23 jugats abans d'hora) no compten.
    dies = pd.to_datetime(pas["Data"])
    info_j = pas.assign(D=dies).groupby("Jornada").agg(n=("D", "size"), dia=("D", "median"))
    completes_j = info_j[info_j["n"] >= 5]
    darrera = int((completes_j if len(completes_j) else info_j)["dia"].idxmax())
    sense = pas[pas["Jornada"] != darrera]
    abans = (enc_2526 + (sense["Encert"] == "✅").sum()) / (n_2526 + len(sense)) * 100
    delta = f"{enc_tot / n_tot * 100 - abans:+.2f} punts amb la jornada {darrera}"

# "Sempre local" i la mitjana per temporada, sobre EXACTAMENT els mateixos partits
loc_2526 = int((df_val["Res"] == "H").sum())
loc_2627 = int((pas["Resultat"] == "H").sum()) if len(pas) else 0
local_tot = (loc_2526 + loc_2627) / n_tot * 100
mitjanes = [enc_2526 / n_2526 * 100] + ([enc_2627 / len(pas) * 100] if len(pas) else [])
mitjana_temp = sum(mitjanes) / len(mitjanes)

st.markdown(f"#### En directe · 2025/26 + 2026/27 ({n_tot} partits jugats)")
d1, d2, d3, d4 = st.columns(4)
d1.metric("Model millorat · 2025/26 + 2026/27", f"{enc_tot / n_tot * 100:.2f} %", delta)
d1.caption(f"{enc_tot} de {n_tot} encertats")
if len(pas):
    abans_27 = (sense["Encert"] == "✅").sum() / len(sense) * 100 if len(sense) else None
    delta_27 = f"{enc_2627 / len(pas) * 100 - abans_27:+.2f} punts amb la jornada {darrera}" if abans_27 is not None else None
    d2.metric("Model millorat · 2026/27", f"{enc_2627 / len(pas) * 100:.2f} %", delta_27)
    d2.caption(f"{enc_2627} de {len(pas)} encertats")
else:
    d2.metric("Model millorat · 2026/27", "—")
d3.metric("Sempre local", f"{local_tot:.2f} %")
d3.caption(f"{loc_2526 + loc_2627} de {n_tot} van ser victòria local")
d4.metric("A l'atzar", "33,33 %")
st.caption("Tot aquest bloc es posa al dia sol cada vegada que es juga una jornada.")

t1, t0, t2, t3, t4, t5, t6 = st.tabs(["📅 Jornades", "📊 Estadístiques", "🔮 Un partit", "✍️ Jornada a mà",
                                      "📈 Encert per temporada", "⚖️ Models", "🧩 Variables"])
COLS_PASSADES = ["Data", "Local", "Visitant", "Local (%)", "Empat (%)", "Visitant (%)", "Predicció", "Gols", "Resultat", "Encert"]

with t1:
    a, b = st.columns([1, 3])
    if a.button("🔄 Actualitzar resultats de la web"):
        actualitza.clear()
        st.rerun()
    b.info("\n\n".join(estat["avisos"]))
    pend = estat["pendents"]

    # Un sol selector amb les jornades jugades i les que falten
    jugades = sorted(int(j) for j in pas["Jornada"].unique()) if len(pas) else []
    pendents_j = sorted(int(j) for j in pend["Jornada"].unique())
    totes = sorted(set(jugades) | set(pendents_j))

    def etiqueta(j):
        parts = []
        if j in jugades:
            p = pas[pas["Jornada"] == j]
            parts.append(f"{(p['Encert'] == '✅').sum()} de {len(p)} encerts")
        if j in pendents_j:
            f = pend[pend["Jornada"] == j]
            d = f["Data"].dropna()
            rang = f"{d.min():%d/%m} - {d.max():%d/%m} · " if len(d) else ""
            parts.append(f"{rang}{len(f)} per jugar")
        nom = "Partits pendents" if j == 0 else f"Jornada {j}"
        return nom + " · " + " · ".join(parts)

    if not totes:
        st.info("No hi ha partits per mostrar.")
    else:
        # Per defecte: la PROPERA jornada de veritat (la més pròxima en data que encara té
        # la majoria de partits per jugar). Un partit ajornat solt d'una jornada antiga no compta.
        def propera_jornada():
            if not pendents_j:
                return jugades[-1] if jugades else totes[-1]
            info = pend.groupby("Jornada").agg(n=("EqL", "size"), primer=("Data", "min"))
            completes = info[info["n"] >= 5]
            if len(completes):
                return int(completes.sort_values(["primer"], na_position="last").index[0])
            return int(info.sort_values(["primer"], na_position="last").index[0])
        inici = totes.index(propera_jornada())
        j = st.selectbox("Tria una jornada (les jugades et diuen quantes va encertar el model)", totes,
                         index=inici, format_func=etiqueta)

        if j in jugades:
            p = pas[pas["Jornada"] == j]
            enc = (p["Encert"] == "✅").sum()
            st.markdown(f"##### Partits jugats · el model en va encertar **{enc} de {len(p)}** ({enc / len(p) * 100:.0f} %)")
            vista = p.assign(Data=pd.to_datetime(p["Data"]).dt.strftime("%d/%m/%Y"))
            st.dataframe(vista[COLS_PASSADES], hide_index=True, width="stretch")
            st.caption("Predicció feta amb un model entrenat només amb els partits jugats abans d'aquesta jornada. "
                       "H = local, D = empat, A = visitant.")

        if j in pendents_j:
            f = pend[pend["Jornada"] == j]
            st.markdown("##### Partits per jugar · predicció del model")
            taula = prediu(estat, list(zip(f["EqL"], f["EqV"])))[0]
            taula.insert(0, "Data", f["Data"].dt.strftime("%d/%m %H:%M").fillna("").values)
            st.dataframe(taula, hide_index=True, width="stretch")
            partit = st.selectbox("Tria un partit per veure'l en detall", [f"{l} - {v}" for l, v in zip(f["EqL"], f["EqV"])])
            mostra_partit(estat, *partit.split(" - "))
            st.caption("Les prediccions fan servir la informació fins al darrer partit jugat. "
                       "Per a jornades llunyanes, el model encara no sap què passarà a les jornades d'abans.")

    if len(pas):
        per_j = (pas.groupby("Jornada").agg(Partits=("Encert", "size"), Encerts=("Encert", lambda e: (e == "✅").sum()))
                 .assign(**{"Encert (%)": lambda t: (t["Encerts"] / t["Partits"] * 100).round(1)}))
        with st.expander("Encert per jornada"):
            st.dataframe(per_j, width="stretch")
        st.caption("Cada jornada s'ha predit amb un model entrenat només amb els partits jugats abans d'aquella jornada, "
                   "com si la predicció s'hagués fet aquell dia. H = local, D = empat, A = visitant.")

with t0:
    st.caption("Model original del TdR: Random Forest amb 1000 arbres entrenat des de la 2006/07, validat amb la 2025/26.")
    st.markdown("#### Resultats del TdR (fixos: model original, validació 2025/26)")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Encert RF 2025/26", f"{comparativa.loc[0, 'Encert (%)']:.2f} %")
    k2.metric("Encert mitjà per temporada", f"{per_temporada['Random Forest (%)'].mean():.2f} %")
    k3.metric("Sempre local (2025/26)", f"{local_2526:.2f} %")
    k4.metric("A l'atzar", "33,33 %")
    st.divider()
    st.subheader("Com ho està fent el model a la 2026/27")
    if len(pas) == 0:
        st.info("Encara no s'ha jugat cap partit de la 2026/27.")
    else:
        encerts = (pas["Encert"] == "✅").sum()
        m1, m2, m3 = st.columns(3)
        m1.metric("Encert total 2026/27", f"{encerts / len(pas) * 100:.2f} %")
        m2.metric("Partits encertats", f"{encerts} de {len(pas)}")
        m3.metric("Jornades", f"{pas['Jornada'].nunique()}")
        per_j = (pas.groupby("Jornada").agg(Partits=("Encert", "size"), Encerts=("Encert", lambda e: (e == "✅").sum()))
                 .assign(**{"Encert (%)": lambda t: (t["Encerts"] / t["Partits"] * 100).round(1)}))
        st.bar_chart(per_j["Encert (%)"], y_label="Encert (%)", x_label="Jornada")
        with st.expander("Tots els partits jugats"):
            vista = pas.assign(Data=pd.to_datetime(pas["Data"]).dt.strftime("%d/%m/%Y"))
            st.dataframe(vista[["Jornada"] + COLS_PASSADES], hide_index=True, width="stretch")

with t2:
    eq = estat["equips"]
    c1, c2 = st.columns(2)
    local = c1.selectbox("Equip local", eq, index=eq.index("Barcelona") if "Barcelona" in eq else 0)
    visitant = c2.selectbox("Equip visitant", eq, index=eq.index("Real Madrid") if "Real Madrid" in eq else 1)
    if local == visitant:
        st.warning("Tria dos equips diferents.")
    else:
        mostra_partit(estat, local, visitant)

with t3:
    st.write("Escriu els partits (local i visitant). Hi ha posada la jornada 3 de la Taula 7.")
    jornada3 = [("Santander","Elche"), ("Alaves","Villarreal"), ("Levante","Betis"), ("Sociedad","Espanol"),
                ("Sevilla","Ath Madrid"), ("Real Madrid","Malaga"), ("La Coruna","Valencia"),
                ("Celta","Ath Bilbao"), ("Osasuna","Getafe"), ("Barcelona","Vallecano")]
    entrada = st.data_editor(pd.DataFrame(jornada3, columns=["Local", "Visitant"]), num_rows="dynamic",
                             hide_index=True, column_config={c: st.column_config.SelectboxColumn(c, options=estat["equips"])
                                                             for c in ["Local", "Visitant"]})
    partits = [(l, v) for l, v in zip(entrada["Local"], entrada["Visitant"]) if l and v and l != v]
    if partits:
        st.dataframe(prediu(estat, partits)[0], hide_index=True, width="stretch")

with t4:
    st.subheader("Encert per temporada (entrenant només amb les temporades anteriors)")
    st.pyplot(grafic_temporades(per_temporada))
    st.dataframe(per_temporada.round(2), hide_index=True)

with t5:
    st.subheader("Tres models a la temporada 2025/26")
    st.pyplot(grafic_models(comparativa))
    st.dataframe(comparativa, hide_index=True)
    st.pyplot(grafic_matrius(matrius))
    st.caption("Fixa't en la columna Empat: el Random Forest és l'únic que en prediu alguns.")

with t6:
    st.subheader("Les 10 variables més influents del Random Forest")
    st.pyplot(grafic_importancia(importancia))
    st.dataframe(importancia.round(2), hide_index=True)
