# =====================================================================
# api.py — FastAPI Backend Unificado de TIVA Flow (Render / GitHub)
# 100% retrocompatible con TIVA Flow Flutter (Google Play Store) en /simular
# + Soporte completo 7 fármacos (incl. Sevoflurano, Isoflurano y Desflurano PBPK),
#   /catalogo, /simular-multi (67 interacciones + pEEG/NSRI) y /laboratorio
# =====================================================================
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import numpy as np
from scipy.integrate import odeint

from catalogos import (
    CATALOGO_FARMACOS,
    RANGOS_CLINICOS,
    PD_CONFIG,
    INHAL_PBPK_CONSTANTES,
    SEVO_PBPK_CONSTANTES,
    es_inhalatorio,
    calcular_mac_inhalatorio_mapleson,
    calcular_mac_sevo_mapleson,
)
from farmaco_math import FarmacoMatematica, get_pk_params, clean_arr
from sevo_pbpk import (
    resolver_ke0_sevo,
    simular_sevoflurano_1f,
    simular_sevoflurano_pbpk_1f,
    proyectar_stop_sevo_pbpk,
)
from motor_1f import IsobolasDispatcher, evaluar_modelo_pd, calcular_superficie_3d_1f
from motor_multi import MULTI_INTERACCIONES, MULTI_FARMACOS_META, simular_multi_api
from motor_lab import evaluar_escenario, _salidas_pk_para_farmaco, _entradas_pares_para_farmaco


def _to_dict(obj) -> Dict[str, Any]:
    return obj.model_dump() if hasattr(obj, "model_dump") else obj.dict()


_ALIAS_MODELO_CANONICO = {
    "SEF (Scott 1987 / Edad)": "SEF (Scott 1987)",
    "SEF (Minto 1997 / Edad)": "SEF (Minto 1997)",
    "Probabilidad LOC (Schnider 1999 / Edad)": "Probabilidad LOC ajustada por Edad (Schnider 1999)",
    "EEG Bifásico CUP (Schnider 1999 / Edad)": "EEG Bifásico CUP ajustado por Edad (Schnider 1999)",
    "BIS (Eleveld 2018 / Edad)": "BIS (Eleveld 2018)",
    "BIS con delay (Eleveld 2018 / Edad)": "BIS con delay (Eleveld 2018)",
    "LOC (Smith 1994 / Edad)": "LOC (Smith 1994)",
    "Propofol LOC (Smith 1994 / Edad)": "Propofol LOC (Smith 1994)",
    "Fentanilo LOC (Smith 1994 / Edad)": "Fentanilo LOC (Smith 1994)",
    "Propofol + Fentanilo — LOC (Smith 1994 / Edad)": "Propofol + Fentanilo — LOC (Smith 1994)",
    "BIS (Kreuer 2009)": "BIS (Kreuer 2009 / Edad)",
    "Narcotrend (Kreuer 2009)": "Narcotrend (Kreuer 2009 / Edad)",
}


def _normalizar_nombre_modelo(nombre: Optional[str]) -> Optional[str]:
    if not isinstance(nombre, str):
        return nombre
    if nombre.startswith("PD: "):
        base = nombre[4:]
        return "PD: " + _ALIAS_MODELO_CANONICO.get(base, base)
    return _ALIAS_MODELO_CANONICO.get(nombre, nombre)


def _normalizar_modelo_pk(modelo_pk: str) -> str:
    if modelo_pk == "Ross-Minto 2008 (Pediátrico / Peso Corporal Total y Edad)":
        return "Ross-Minto 2008 (Pediátrico / Híbrido)"
    return modelo_pk


def _clean_nd(obj, decimals: int = 4):
    """Convierte arreglos NumPy N-D a listas JSON seguras (NaN/Inf/None -> None)."""
    if obj is None:
        return None
    arr = np.asarray(obj, dtype=float)
    if arr.ndim == 0:
        val = float(arr)
        return round(val, decimals) if np.isfinite(val) else None
    return [_clean_nd(sub, decimals) for sub in arr]


app = FastAPI(title="TIVA Flow API Motor Matemático", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================================
# 1. ESQUEMAS DE ENTRADA (RETROCOMPATIBLES CON FLUTTER PLAY STORE)
# =====================================================================
class EventoTIVA(BaseModel):
    tipo: str
    ini_min: float
    fin_min: float
    tasa_ug_min: float = 0.0
    # Campos opcionales para Sevoflurano (estándar o PBPK Lerou-Mapleson 2001)
    dial_pct: Optional[float] = None
    fgf_lmin: Optional[float] = None
    fr_rpm: Optional[float] = None
    vt_ml: Optional[float] = None


class PeticionSimulacion(BaseModel):
    farmaco: str = "Fentanilo"
    peso_kg: float
    altura_cm: float
    edad_anos: float
    sexo: str
    modelo_pk: str
    ke0_tpeak: str
    eventos: List[EventoTIVA]
    minutos_simulacion: int = 1440
    modelo_3d: str = "Ninguna"
    isobolograma_2d: str = "Ninguno"
    tipo_grafico_iso: str = "Clásico"
    # Campos opcionales nuevos (ignorados por builds anteriores de Flutter)
    t_stop_min: Optional[float] = None
    stop_dial_pct: float = 0.0
    stop_fgf_lmin: float = 12.0


class ConfigFarmacoMulti(BaseModel):
    modelo_pk: str
    ke0_tpeak: str = "Ninguno"
    eventos: List[EventoTIVA] = Field(default_factory=list)


class PeticionSimulacionMulti(BaseModel):
    peso_kg: float
    altura_cm: float
    edad_anos: float
    sexo: str
    farmacos: Dict[str, ConfigFarmacoMulti]
    interaccion: str = "Ninguno"
    minutos_simulacion: int = 120
    t_eval_min: float = 15.0


class PeticionLaboratorio(BaseModel):
    farmaco: str
    modelo_pk: str
    ke0_str: str = "Ninguno"
    peso_kg: float = 70.0
    altura_cm: float = 170.0
    edad_anos: float = 40.0
    sexo: str = "Masculino"
    dilucion: float = 50.0
    eventos: List[Dict[str, Any]]
    ejes: List[Dict[str, Any]]  # [{"nombre": "Tiempo (min)", "valores": [0, 1, ...]}]
    salidas: List[str]
    t_sim_default: float = 60.0
    pd_model: Optional[str] = None
    iso_model: Optional[str] = None
    co_fijo: float = 1.5
    eeg_sel: str = "Automático"
    umbral_ce: float = 1.0
    t_stop: Optional[float] = None
    c50: Optional[float] = None
    align_stop: bool = False
    norm_stop: bool = False


# =====================================================================
# 2. ENDPOINT DE SALUD Y CATÁLOGO
# =====================================================================
@app.get("/")
def health():
    return {"status": "ok", "service": "TIVA Flow API", "version": "2.1.0"}


@app.get("/catalogo")
def obtener_catalogo() -> Dict[str, Any]:
    return {
        "farmacos": CATALOGO_FARMACOS,
        "rangos_clinicos": RANGOS_CLINICOS,
        "pd_config": PD_CONFIG,
        "multi_interacciones": list(MULTI_INTERACCIONES.keys()),
        "multi_farmacos_meta": MULTI_FARMACOS_META,
        "lab_salidas_pk": {f: _salidas_pk_para_farmaco(f) for f in CATALOGO_FARMACOS},
        "lab_entradas": {f: _entradas_pares_para_farmaco(f) for f in CATALOGO_FARMACOS},
    }


# =====================================================================
# 3. ENDPOINT PRINCIPAL /simular (100% RETROCOMPATIBLE + 5 FÁRMACOS)
# =====================================================================
@app.post("/simular")
def calcular_simulacion_completa(datos: PeticionSimulacion) -> Dict[str, Any]:
    FM = FarmacoMatematica
    farmaco = datos.farmaco
    if farmaco not in CATALOGO_FARMACOS:
        raise HTTPException(status_code=400, detail=f"Fármaco no soportado: {farmaco}")

    modelo_pk_norm = _normalizar_modelo_pk(datos.modelo_pk)
    max_evento_min = max([e.fin_min for e in datos.eventos]) if datos.eventos else 60
    minutos_totales = max(datos.minutos_simulacion, int(max_evento_min) + 60)
    t_sim = np.linspace(0.0, float(minutos_totales), (minutos_totales * 10) + 1)

    insev_arr = None
    mac_arr = None
    pbpk_info = None
    proyeccion_stop = None
    sol_16 = None

    iso_2d_norm = _normalizar_nombre_modelo(datos.isobolograma_2d) or "Ninguno"
    modelo_3d_norm = _normalizar_nombre_modelo(datos.modelo_3d) or "Ninguna"

    # --- A. SIMULACIÓN PK (IV vs Inhalatorios Estándar/PBPK: Sevo, Iso, Des) ---
    if es_inhalatorio(farmaco):
        c_inh = INHAL_PBPK_CONSTANTES.get(farmaco, SEVO_PBPK_CONSTANTES)
        dial_max = float(c_inh["dial_max_pct"])
        mac_edad = calcular_mac_inhalatorio_mapleson(datos.edad_anos, farmaco)
        es_pbpk = "PBPK" in str(modelo_pk_norm or "")
        defs = c_inh["defaults_evento"]

        if es_pbpk:
            tramos_pbpk = []
            last_fr, last_tv = defs["fr"], defs["tv"]
            for ev in datos.eventos:
                if ev.ini_min < ev.fin_min:
                    dial_raw = ev.dial_pct if ev.dial_pct is not None else ev.tasa_ug_min
                    dial_v = max(0.0, min(dial_max, float(dial_raw)))
                    fgf_v = ev.fgf_lmin if ev.fgf_lmin is not None else defs["fgf"]
                    fr_v = ev.fr_rpm if ev.fr_rpm is not None else defs["fr"]
                    tv_v = ev.vt_ml if ev.vt_ml is not None else defs["tv"]
                    tramos_pbpk.append((float(ev.ini_min), float(ev.fin_min), dial_v, float(fgf_v), float(fr_v), float(tv_v)))
                    last_fr, last_tv = float(fr_v), float(tv_v)

            insev_arr, Cp, Ce, mac_arr, sol_16, pbpk_info = simular_sevoflurano_pbpk_1f(
                t_sim, tramos_pbpk, datos.peso_kg, datos.altura_cm, datos.sexo, datos.edad_anos,
                farmaco=farmaco,
            )
            if datos.t_stop_min is not None:
                proyeccion_stop = proyectar_stop_sevo_pbpk(
                    sol_16, t_sim, datos.t_stop_min,
                    datos.peso_kg, datos.altura_cm, datos.sexo, datos.edad_anos,
                    dial_stop=datos.stop_dial_pct, fgf_stop=datos.stop_fgf_lmin,
                    fr_actual=last_fr, tv_actual=last_tv,
                    farmaco=farmaco,
                )
        else:
            ke0_s = resolver_ke0_sevo(datos.ke0_tpeak)
            tramos_s = [
                (float(ev.ini_min), float(ev.fin_min), max(0.0, float(ev.dial_pct if ev.dial_pct is not None else ev.tasa_ug_min)))
                for ev in datos.eventos if ev.ini_min < ev.fin_min
            ]
            Cp, Ce = simular_sevoflurano_1f(t_sim, tramos_s, ke0_s)
            mac_arr = Cp / max(0.05, mac_edad)
            if datos.t_stop_min is not None:
                u50 = round(0.34 * mac_edad, 2)
                u95 = round(0.18 * mac_edad, 2)
                idx_now = int(np.abs(t_sim - datos.t_stop_min).argmin())
                ce_now = float(Ce[idx_now])
                if ke0_s <= 0.0 or ce_now <= 0.0:
                    t50, t95 = 0.0, 0.0
                else:
                    t50 = float(np.log(ce_now / u50) / ke0_s) if ce_now > u50 else 0.0
                    t95 = float(np.log(ce_now / u95) / ke0_s) if ce_now > u95 else 0.0
                proyeccion_stop = {
                    "mac_edad": float(mac_edad),
                    "umbral_50_ce": float(u50),
                    "umbral_95_ce": float(u95),
                    "t_despertar_50_min": t50 if t50 <= 720.0 else None,
                    "etsev_al_50": None,
                    "t_despertar_95_min": t95 if t95 <= 720.0 else None,
                    "etsev_al_95": None,
                    "dial_stop": 0.0,
                    "fgf_stop": float(datos.stop_fgf_lmin),
                    "fr_rpm": defs["fr"],
                    "vt_ml": defs["tv"],
                }
    else:
        k10, k12, k21, k13, k31, ke0, V1, V2, V3 = get_pk_params(
            farmaco, modelo_pk_norm, datos.ke0_tpeak,
            datos.peso_kg, datos.altura_cm, datos.sexo, datos.edad_anos
        )
        escala_conc = 0.001 if farmaco == "Propofol" else 1.0

        if not datos.eventos or V1 <= 0.0:
            Cp = np.zeros_like(t_sim, dtype=float)
            Ce = np.zeros_like(t_sim, dtype=float)
        else:
            def ode_sys(y, t_ode):
                x1, x2, x3, ce = y
                entrada_total = sum(
                    ev.tasa_ug_min for ev in datos.eventos
                    if ev.ini_min <= t_ode < ev.fin_min or (t_ode == ev.fin_min and ev.fin_min == float(minutos_totales))
                )
                dx1 = entrada_total - (k10 + k12 + k13) * x1 + k21 * x2 + k31 * x3
                return [dx1, k12 * x1 - k21 * x2, k13 * x1 - k31 * x3, ke0 * ((x1 / V1) * escala_conc - ce)]

            puntos_criticos = sorted(list({
                t for ev in datos.eventos for t in (ev.ini_min, ev.fin_min) if 0.0 <= t <= float(minutos_totales)
            }))
            sol = odeint(ode_sys, [0.0, 0.0, 0.0, 0.0], t_sim, tcrit=puntos_criticos if puntos_criticos else None)
            Cp = np.clip((sol[:, 0] / V1) * escala_conc, 0.0, None)
            Ce = np.clip(sol[:, 3], 0.0, None)

    # --- B. ALERTAS CLÍNICAS ---
    torax_lenoso = np.zeros_like(t_sim, dtype=bool)
    depresion_resp = np.zeros_like(t_sim, dtype=bool)
    apnea = np.zeros_like(t_sim, dtype=bool)
    if farmaco == "Fentanilo":
        grad_cp = np.gradient(Cp, t_sim)
        is_rig = False
        for i in range(len(t_sim)):
            if not is_rig and Cp[i] >= 21.5 and grad_cp[i] > 0.1:
                is_rig = True
            elif is_rig and Cp[i] <= 6.9:
                is_rig = False
            torax_lenoso[i] = is_rig
        depresion_resp = Ce >= 1.0
    elif farmaco == "Remifentanilo":
        apnea = Ce >= 1.5

    # --- C. MODELOS FARMACODINÁMICOS (PD PUROS + ALIAS LEGACY FLUTTER PLAY STORE) ---
    pd_arrays: Dict[str, list] = {}
    cat_f = CATALOGO_FARMACOS[farmaco]
    modelos_pd_puros = []
    for k_pd in ("modelos_pd", "modelos_pd_adulto", "modelos_pd_pediatrico"):
        for m in cat_f.get(k_pd, []):
            if m != "Ninguno" and m not in modelos_pd_puros:
                modelos_pd_puros.append(m)

    for nm in modelos_pd_puros:
        arr = evaluar_modelo_pd(nm, farmaco, Ce, Cp, datos.edad_anos)
        if nm in ("BIS con delay (Eleveld 2018)", "BIS con delay (Eleveld 2018 / Edad)"):
            delay_min = float(FM.eleveld_2018_bis_delay_min(datos.edad_anos))
            arr = np.interp(t_sim - delay_min, t_sim, arr, left=93.0)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        pd_arrays[nm] = np.round(arr, 2).tolist()

    # Alias legacy exactos consumidos por la versión actual de Flutter en Google Play Store
    if farmaco == "Fentanilo":
        _alias_f = (
            ("Frecuencia Borde Espectral (Scott 1985)", "SEF (Scott 1985)"),
            ("Frecuencia Borde Espectral (Scott 1987)", "SEF (Scott 1987)"),
            ("Frecuencia Borde Espectral (Scott 1991)", "SEF (Scott 1991)"),
            ("Probabilidad EVA < 5 al aplicar 20N (Bae 2020)", "Probabilidad de VAS < 5 al aplicar 20 N (Bae 2020)"),
            ("Indice Ventilacion Minuto (Balanza 2022)", "IVM (Balanza 2022)"),
            ("Ventilacion Minuto (Mildh 2001)", "VM (Mildh 2001)"),
            ("Frecuencia Respiratoria (Mildh 2001)", "FR (Mildh 2001)"),
        )
        for _dst, _src in _alias_f:
            if _src in pd_arrays:
                pd_arrays[_dst] = pd_arrays[_src]
        pd_arrays["BIS (Jeleazcov 2008)"] = np.round(FM.jeleazcov_2008_bis(0.0, 0.0, Ce), 2).tolist()
        pd_arrays["BIS (Wiczling 2016)"] = np.round(FM.wiczling_2016_bis(0.0, Ce), 2).tolist()
        pd_arrays["BIS (Bienert 2020)"] = np.round(FM.bienert_2020_bis(0.0, Ce), 2).tolist()
    elif farmaco == "Remifentanilo":
        _alias_r = (
            ("Frecuencia Borde Espectral (Minto 1997)", "SEF (Minto 1997)"),
            ("Frecuencia Borde Espectral (Egan 1996)", "SEF (Egan 1996)"),
            ("Frecuencia Borde Espectral (Eleveld 2017)", "SEF (Eleveld 2017)"),
            ("Factor Tolerancia al Estimulo Mecanico (Abad 2022)", "Factor de Tolerancia al Estimulo Mecanico (Abad 2022)"),
        )
        for _dst, _src in _alias_r:
            if _src in pd_arrays:
                pd_arrays[_dst] = pd_arrays[_src]
        pd_arrays["BIS (Jeleazcov 2008)"] = np.round(FM.jeleazcov_2008_bis(0.0, Ce, 0.0), 2).tolist()

    # --- D. ISÓBOLAS CLÁSICAS 2D (TODOS LOS 5 FÁRMACOS VIA IsobolasDispatcher) ---
    pico_pk = float(max(np.max(Cp), np.max(Ce))) if len(Cp) > 0 else 0.0
    base_max = pico_pk * 1.1 if pico_pk > 0 else 10.0
    if farmaco == "Ketamina":
        ce_y_clasico = np.linspace(0.0, max(base_max, 1000.0), 120)
    elif farmaco == "Remifentanilo":
        max_y = max(base_max, 15.0)
        corte_bajo = min(3.0, max_y)
        ce_y_clasico = np.unique(np.round(np.concatenate([
            np.linspace(0.0, corte_bajo, 100),
            np.linspace(corte_bajo, max_y, 60)
        ]), 4))
    elif es_inhalatorio(farmaco):
        min_y_gas = 12.0 if farmaco == "Desflurano" else 6.0
        ce_y_clasico = np.linspace(0.0, max(base_max, min_y_gas), 100)
    else:
        ce_y_clasico = np.linspace(0.0, max(base_max, 15.0), 100)

    isobolas_clasicas: Dict[str, Any] = {"ce_farmaco": ce_y_clasico.tolist()}
    iso_catalogo = [i for i in cat_f.get("isobologramas", []) if i != "Ninguno"]
    iso_res_cache = {}
    for iso_nom in iso_catalogo:
        r_cls = IsobolasDispatcher.calcular_2d(iso_nom, ce_y_clasico, 0.0, datos.edad_anos, farmaco)
        iso_res_cache[iso_nom] = r_cls
        # En Jonkman 2018, mantener convención legacy Flutter (ce_50=Vent 50%, ce_95=Vent 80%)
        if "Jonkman" in iso_nom:
            isobolas_clasicas[iso_nom] = {"ce_50": clean_arr(r_cls["x95"]), "ce_95": clean_arr(r_cls["x50"])}
        else:
            isobolas_clasicas[iso_nom] = {"ce_50": clean_arr(r_cls["x50"]), "ce_95": clean_arr(r_cls["x95"])}

    # --- E. MODO DINÁMICO 2D (CON pEEG Y NSRI PROYECTADO) ---
    # Opción A: inhalatorios usan etGAS% (Cp) en isobologramas y proyecciones pEEG/NSRI
    conc_iso = Cp if es_inhalatorio(farmaco) else Ce

    grafico_dinamico_iso: Dict[str, Any] = {"activo": False}
    if iso_2d_norm not in ("Ninguno", "Ninguna") and iso_2d_norm in iso_res_cache and datos.tipo_grafico_iso != "Clásico":
        r_dyn = IsobolasDispatcher.calcular_2d(
            iso_2d_norm,
            conc_iso,
            float(conc_iso[-1]) if len(conc_iso) > 0 else 0.0,
            datos.edad_anos,
            farmaco,
        )
        req50_arr = r_dyn["x95"] if "Jonkman" in iso_2d_norm else r_dyn["x50"]
        req95_arr = r_dyn["x50"] if "Jonkman" in iso_2d_norm else r_dyn["x95"]
        base_50 = float(r_dyn["base_50"]) if r_dyn.get("base_50") is not None else np.nan
        base_95 = float(r_dyn["base_95"]) if r_dyn.get("base_95") is not None else np.nan
        unit = r_dyn["unit"]
        nombre_droga = iso_2d_norm.split(" ")[0]
        etiqueta_droga = "etSEV" if nombre_droga == "Sevoflurano" else nombre_droga
        curvas = []

        if "Requerimiento" in datos.tipo_grafico_iso:
            curvas.append({"nombre": f"Req. 50% ({unit})", "color": "#ba68c8", "es_linea_punteada": True, "es_eje_secundario": False, "es_area": False, "datos": clean_arr(req50_arr)})
            curvas.append({"nombre": f"Req. 95% ({unit})", "color": "#7b1fa2", "es_linea_punteada": False, "es_eje_secundario": False, "es_area": False, "datos": clean_arr(req95_arr)})

            tipo_iso = datos.tipo_grafico_iso
            if any(kw in tipo_iso for kw in ("BIS", "PSI", "SE ", "RE ", "NSRI")):
                is_prop = "Propofol" in iso_2d_norm
                is_sevo = "Sevoflurano" in iso_2d_norm
                is_fent = "Fentanilo" in iso_2d_norm
                is_remi = "Remifentanilo" in iso_2d_norm
                bis50_arr, bis95_arr, lbl_eeg = None, None, "BIS"

                if "NSRI" in tipo_iso:
                    lbl_eeg = "NSRI"
                    if farmaco == "Propofol" and is_remi:
                        bis50_arr, bis95_arr = FM.hannivoort_2016_nsri(0.0, conc_iso, req50_arr), FM.hannivoort_2016_nsri(0.0, conc_iso, req95_arr)
                    elif farmaco == "Propofol" and is_sevo:
                        bis50_arr, bis95_arr = FM.hannivoort_2016_nsri(req50_arr, conc_iso, 0.0), FM.hannivoort_2016_nsri(req95_arr, conc_iso, 0.0)
                    elif farmaco == "Sevoflurano" and is_remi:
                        bis50_arr, bis95_arr = FM.hannivoort_2016_nsri(conc_iso, 0.0, req50_arr), FM.hannivoort_2016_nsri(conc_iso, 0.0, req95_arr)
                    elif farmaco == "Sevoflurano" and is_prop:
                        bis50_arr, bis95_arr = FM.hannivoort_2016_nsri(conc_iso, req50_arr, 0.0), FM.hannivoort_2016_nsri(conc_iso, req95_arr, 0.0)
                    elif farmaco == "Remifentanilo" and is_prop:
                        bis50_arr, bis95_arr = FM.hannivoort_2016_nsri(0.0, req50_arr, conc_iso), FM.hannivoort_2016_nsri(0.0, req95_arr, conc_iso)
                    elif farmaco == "Remifentanilo" and is_sevo:
                        bis50_arr, bis95_arr = FM.hannivoort_2016_nsri(req50_arr, 0.0, conc_iso), FM.hannivoort_2016_nsri(req95_arr, 0.0, conc_iso)
                elif farmaco == "Propofol":
                    if is_fent:
                        if "Wiczling" in tipo_iso:
                            bis50_arr, bis95_arr = FM.wiczling_2016_prop_principal_bis(req50_arr, conc_iso), FM.wiczling_2016_prop_principal_bis(req95_arr, conc_iso)
                        elif "Bienert" in tipo_iso:
                            bis50_arr, bis95_arr = FM.bienert_2020_prop_principal_bis(req50_arr, conc_iso), FM.bienert_2020_prop_principal_bis(req95_arr, conc_iso)
                        elif "Jeleazcov" in tipo_iso:
                            bis50_arr, bis95_arr = FM.jeleazcov_2008_prop_principal_bis(req50_arr, conc_iso, "Fentanilo"), FM.jeleazcov_2008_prop_principal_bis(req95_arr, conc_iso, "Fentanilo")
                    elif is_remi:
                        if "PSI" in tipo_iso:
                            lbl_eeg = "PSI"
                            bis50_arr, bis95_arr = FM.kuizenga_2019_prop_principal_prob(req50_arr, conc_iso), FM.kuizenga_2019_prop_principal_prob(req95_arr, conc_iso)
                        elif "Bouillon" in tipo_iso:
                            bis50_arr, bis95_arr = FM.bouillon_2004_prop_principal_bis(req50_arr, conc_iso), FM.bouillon_2004_prop_principal_bis(req95_arr, conc_iso)
                        elif "Jeleazcov" in tipo_iso:
                            bis50_arr, bis95_arr = FM.jeleazcov_2008_prop_principal_bis(req50_arr, conc_iso, "Remifentanilo"), FM.jeleazcov_2008_prop_principal_bis(req95_arr, conc_iso, "Remifentanilo")
                elif farmaco == "Sevoflurano" and is_remi:
                    if "PSI" in tipo_iso:
                        lbl_eeg = "PSI"
                        bis50_arr, bis95_arr = FM.kuizenga_2019_sevo_principal_prob(req50_arr, conc_iso), FM.kuizenga_2019_sevo_principal_prob(req95_arr, conc_iso)
                    elif tipo_iso == "Requerimiento Dinámico BIS":
                        bis50_arr, bis95_arr = FM.manyam_2007_sevo_principal_bis(req50_arr, conc_iso), FM.manyam_2007_sevo_principal_bis(req95_arr, conc_iso)
                    elif "laringoscopia" in tipo_iso:
                        is_post = "post" in tipo_iso
                        if "SE " in tipo_iso: e0, gm, c50r, c50s, lbl_eeg = 97.1, 1.87, 16.2, (2.13 if is_post else 1.82), "SE"
                        elif "RE " in tipo_iso: e0, gm, c50r, c50s, lbl_eeg = 103.0, 2.08, 18.2, (2.24 if is_post else 1.88), "RE"
                        else: e0, gm, c50r, c50s, lbl_eeg = 89.5, 1.88, 27.3, (2.29 if is_post else 1.99), "BIS"
                        bis50_arr, bis95_arr = FM.heyse_2014_sevo_principal_prob(req50_arr, conc_iso, e0, c50s, c50r, gm), FM.heyse_2014_sevo_principal_prob(req95_arr, conc_iso, e0, c50s, c50r, gm)
                elif farmaco == "Fentanilo" and is_remi and "Jeleazcov" in tipo_iso:
                    bis50_arr, bis95_arr = FM.jeleazcov_2008_bis(0.0, req50_arr, conc_iso), FM.jeleazcov_2008_bis(0.0, req95_arr, conc_iso)
                elif farmaco == "Remifentanilo" and is_fent and "Jeleazcov" in tipo_iso:
                    bis50_arr, bis95_arr = FM.jeleazcov_2008_bis(0.0, conc_iso, req50_arr), FM.jeleazcov_2008_bis(0.0, conc_iso, req95_arr)
                elif farmaco == "Fentanilo" and is_prop:
                    if "Wiczling" in tipo_iso:
                        bis50_arr, bis95_arr = FM.wiczling_2016_bis(req50_arr, conc_iso), FM.wiczling_2016_bis(req95_arr, conc_iso)
                    elif "Bienert" in tipo_iso:
                        bis50_arr, bis95_arr = FM.bienert_2020_bis(req50_arr, conc_iso), FM.bienert_2020_bis(req95_arr, conc_iso)
                    elif "Jeleazcov" in tipo_iso:
                        bis50_arr, bis95_arr = FM.jeleazcov_2008_bis(req50_arr, 0.0, conc_iso), FM.jeleazcov_2008_bis(req95_arr, 0.0, conc_iso)
                elif farmaco == "Remifentanilo":
                    if "PSI" in tipo_iso:
                        lbl_eeg = "PSI"
                        f_s = "Propofol" if is_prop else "Sevoflurano"
                        bis50_arr, bis95_arr = FM.kuizenga_2019_prob(req50_arr, f_s, "PSI", conc_iso), FM.kuizenga_2019_prob(req95_arr, f_s, "PSI", conc_iso)
                    elif is_prop and "Jeleazcov" in tipo_iso:
                        bis50_arr, bis95_arr = FM.jeleazcov_2008_bis(req50_arr, conc_iso, 0.0), FM.jeleazcov_2008_bis(req95_arr, conc_iso, 0.0)
                    elif is_prop and "BIS" in tipo_iso:
                        bis50_arr, bis95_arr = FM.bouillon_2004_bis(req50_arr, conc_iso), FM.bouillon_2004_bis(req95_arr, conc_iso)
                    elif is_sevo:
                        if tipo_iso == "Requerimiento Dinámico BIS":
                            bis50_arr, bis95_arr = FM.estimar_bis_global(req50_arr, conc_iso), FM.estimar_bis_global(req95_arr, conc_iso)
                        elif "laringoscopia" in tipo_iso:
                            is_post = "post" in tipo_iso
                            if "SE " in tipo_iso: e0, gm, c50r, c50s, lbl_eeg = 97.1, 1.87, 16.2, (2.13 if is_post else 1.82), "SE"
                            elif "RE " in tipo_iso: e0, gm, c50r, c50s, lbl_eeg = 103.0, 2.08, 18.2, (2.24 if is_post else 1.88), "RE"
                            else: e0, gm, c50r, c50s, lbl_eeg = 89.5, 1.88, 27.3, (2.29 if is_post else 1.99), "BIS"
                            bis50_arr, bis95_arr = FM.heyse_2014_prob(req50_arr, conc_iso, e0, c50s, c50r, gm), FM.heyse_2014_prob(req95_arr, conc_iso, e0, c50s, c50r, gm)

                if bis50_arr is not None and bis95_arr is not None:
                    curvas.append({"nombre": f"{lbl_eeg} si Req. 50%", "color": "#4dd0e1", "es_linea_punteada": True, "es_eje_secundario": True, "es_area": False, "datos": clean_arr(bis50_arr)})
                    curvas.append({"nombre": f"{lbl_eeg} si Req. 95%", "color": "#00acc1", "es_linea_punteada": False, "es_eje_secundario": True, "es_area": False, "datos": clean_arr(bis95_arr)})

        elif "Ahorro" in datos.tipo_grafico_iso:
            b50_ok = (not np.isnan(base_50)) and (base_50 > 0)
            b95_ok = (not np.isnan(base_95)) and (base_95 > 0)
            ahorro_50 = (1.0 - req50_arr / base_50) * 100.0 if b50_ok else np.zeros_like(conc_iso)
            ahorro_95 = (1.0 - req95_arr / base_95) * 100.0 if b95_ok else np.zeros_like(conc_iso)
            curvas.append({"nombre": "Ahorro 50% (%)", "color": "#ba68c8", "es_linea_punteada": True, "es_eje_secundario": False, "es_area": False, "datos": clean_arr(ahorro_50)})
            curvas.append({"nombre": "Ahorro 95% (%)", "color": "#7b1fa2", "es_linea_punteada": False, "es_eje_secundario": False, "es_area": False, "datos": clean_arr(ahorro_95)})

        elif "Contribución" in datos.tipo_grafico_iso:
            is_95 = "95%" in datos.tipo_grafico_iso
            req_arr = req95_arr if is_95 else req50_arr
            base_val = base_95 if is_95 else base_50
            ahorro_arr = np.clip((1.0 - req_arr / base_val) * 100.0, 0.0, 100.0) if (not np.isnan(base_val)) and (base_val > 0) else np.zeros_like(conc_iso)
            curvas.append({"nombre": f"Aporte {farmaco} (%)", "color": "#4caf50", "es_linea_punteada": False, "es_eje_secundario": False, "es_area": True, "datos": clean_arr(ahorro_arr)})
            curvas.append({"nombre": f"Aporte {nombre_droga} (%)", "color": "#ff9800", "es_linea_punteada": False, "es_eje_secundario": False, "es_area": True, "datos": clean_arr(np.full_like(conc_iso, 100.0))})

        grafico_dinamico_iso = {
            "activo": True,
            "titulo_grafico": f"{datos.tipo_grafico_iso} - {iso_2d_norm}",
            "etiqueta_y": f"{etiqueta_droga} ({unit})" if "Requerimiento" in datos.tipo_grafico_iso else "Porcentaje (%)",
            "etiqueta_y2": ("NSRI Proyectado" if "NSRI" in datos.tipo_grafico_iso else "EEG Proyectado") if "Requerimiento" in datos.tipo_grafico_iso else None,
            "limite_y": 105.0 if "Requerimiento" not in datos.tipo_grafico_iso else None,
            "curvas": curvas,
        }

    # --- F. SUPERFICIE 3D UNIFICADA (5 FÁRMACOS) ---
    superficie_3d: Dict[str, Any] = {}
    if modelo_3d_norm not in ("Ninguna", "Ninguno") and modelo_3d_norm in isobolas_clasicas:
        superficie_3d = calcular_superficie_3d_1f(
            farmaco, modelo_3d_norm, datos.edad_anos, base_max,
            isobolas_clasicas[modelo_3d_norm]["ce_50"],
            isobolas_clasicas[modelo_3d_norm]["ce_95"],
            ce_y_clasico, res=25,
        )

    # --- G. RESPUESTA (100% RETROCOMPATIBLE + CAMPOS OPCIONALES NUEVOS) ---
    resp = {
        "tiempo_minutos": np.round(t_sim, 2).tolist(),
        "cp": np.round(Cp, 3).tolist(),
        "ce": np.round(Ce, 3).tolist(),
        "alertas_clinicas": {
            "torax_lenoso": torax_lenoso.tolist(),
            "depresion_respiratoria": depresion_resp.tolist(),
            "apnea": apnea.tolist(),
        },
        "farmacodinamia_pd": pd_arrays,
        "isobolas_interaccion": isobolas_clasicas,
        "grafico_dinamico_iso": grafico_dinamico_iso,
        "superficie_3d": superficie_3d,
    }
    if insev_arr is not None:
        resp["insev"] = np.round(insev_arr, 3).tolist()
    if mac_arr is not None:
        resp["mac"] = np.round(mac_arr, 3).tolist()
    if pbpk_info is not None:
        resp["pbpk_info"] = pbpk_info
    if proyeccion_stop is not None:
        resp["proyeccion_stop"] = proyeccion_stop
    return resp


# =====================================================================
# 4. ENDPOINT MULTI-FÁRMACO (2 O MÁS FÁRMACOS + pEEG / NSRI)
# =====================================================================
@app.post("/simular-multi")
def calcular_simulacion_multi(datos: PeticionSimulacionMulti) -> Dict[str, Any]:
    cfg_dict = {
        k: {
            "modelo_pk": _normalizar_modelo_pk(v.modelo_pk),
            "ke0_tpeak": v.ke0_tpeak,
            "eventos": [_to_dict(e) for e in v.eventos],
        }
        for k, v in datos.farmacos.items()
    }
    return simular_multi_api(
        peso=datos.peso_kg,
        altura=datos.altura_cm,
        sexo=datos.sexo,
        edad=datos.edad_anos,
        farmacos_config=cfg_dict,
        interaccion=_normalizar_nombre_modelo(datos.interaccion) or "Ninguno",
        minutos_simulacion=datos.minutos_simulacion,
        t_eval_min=datos.t_eval_min,
    )


# =====================================================================
# 5. ENDPOINT LABORATORIO DIMENSIONAL (2D–5D)
# =====================================================================
@app.post("/laboratorio")
def calcular_laboratorio(datos: PeticionLaboratorio) -> Dict[str, Any]:
    if datos.farmaco not in CATALOGO_FARMACOS:
        raise HTTPException(status_code=400, detail=f"Fármaco no soportado: {datos.farmaco}")

    modelo_pk_norm = _normalizar_modelo_pk(datos.modelo_pk)
    _c50_defaults = {
        "Sevoflurano": 1.8,
        "Isoflurano": 1.17,
        "Desflurano": 6.6,
        "Propofol": 1.68,
    }
    c50_default = _c50_defaults.get(datos.farmaco, 1.0)
    pd_model_norm = _normalizar_nombre_modelo(datos.pd_model)
    iso_model_norm = _normalizar_nombre_modelo(datos.iso_model)
    salidas_map = [(s_orig, _normalizar_nombre_modelo(s_orig) or s_orig) for s_orig in datos.salidas]
    salidas_norm = [s_n for _, s_n in salidas_map]
    item = {
        "label": modelo_pk_norm,
        "tag": "",
        "farmaco": datos.farmaco,
        "modelo_pk": modelo_pk_norm,
        "ke0_str": datos.ke0_str,
        "pd_model": pd_model_norm,
        "iso_model": iso_model_norm,
        "c50": datos.c50 if datos.c50 is not None else c50_default,
        "eventos": datos.eventos,
        "dilucion": datos.dilucion,
        "peso": datos.peso_kg,
        "altura": datos.altura_cm,
        "edad": datos.edad_anos,
        "sexo": datos.sexo,
        "t_stop": datos.t_stop,
    }
    ejes_lista = [(e["nombre"], np.asarray(e["valores"], dtype=float)) for e in datos.ejes]
    res = evaluar_escenario(
        item, ejes_lista, salidas_norm, datos.t_sim_default,
        co_fijo=datos.co_fijo, eeg_sel=datos.eeg_sel, umbral_ce=datos.umbral_ce,
        align_stop=datos.align_stop, norm_stop=datos.norm_stop,
    )
    if res is None:
        return {"error": "No hay eventos activos para simular."}
    if "_error" in res:
        raise HTTPException(status_code=400, detail=res["_error"])

    out_json = {}
    for k_orig, k_norm in salidas_map:
        if k_norm in res:
            out_json[k_orig] = _clean_nd(res[k_norm], decimals=4)
    return {
        "salidas": out_json,
        "unidad_iso": res.get("_unit", ""),
    }
