# =====================================================================
# sevo_pbpk.py — Motor Inhalatorio y PBPK 16 Compartimentos (Sevo / Iso / Des)
# Lerou & Booij (BJA 2001), Mapleson (1996/1998), Olofsen (1999), Rehberg (1999), Kreuer (2009), Katoh (1993)
# =====================================================================
import re
import numpy as np
from scipy.linalg import expm
from typing import List, Tuple, Dict, Any, Optional
from catalogos import (
    INHAL_PBPK_CONSTANTES,
    SEVO_PBPK_CONSTANTES,
    calcular_mac_inhalatorio_mapleson,
    calcular_mac_sevo_mapleson,
)


def resolver_ke0_sevo(ke0_str) -> float:
    """Devuelve ke0 (min⁻¹) para fármacos inhalatorios (Olofsen 1999, Rehberg 1999, Kreuer 2009) o 0.0 si es inmediato."""
    txt = str(ke0_str or '')
    if not txt or 'Equilibrio inmediato' in txt or txt == 'Ninguno':
        return 0.0
    m = re.search(r'Ke0\s+([0-9]+(?:\.[0-9]+)?)', txt)
    if m:
        return float(m.group(1))
    if '0.198' in txt:
        return 0.198
    if '0.224' in txt:
        return 0.224
    if '0.23' in txt:
        return 0.23
    if '0.14' in txt:
        return 0.14
    return 0.0


def extraer_tramos_sevo(slots_eval):
    """Convierte las filas de eventos de 1 Fármaco en tramos (ini, fin, etsev_pct) para Sevoflurano."""
    tramos = []
    for s in slots_eval:
        d = float(s['dosis'].value)
        ini = float(s['ini'].value)
        fin = float(s['fin'].value)
        if ini < fin and d > 0.0:
            tramos.append((ini, fin, d))
    return tramos


def simular_sevoflurano_1f(t_array: np.ndarray, tramos, ke0: float):
    """Genera (etsev_array, ce_array) exactos para Sevoflurano por tramos y ke0 opcional (min⁻¹)."""
    etsev = np.zeros_like(t_array, dtype=float)
    t_end = float(t_array[-1]) if len(t_array) > 0 else 1440.0
    for ini, fin, val in tramos:
        mask = (t_array >= ini) & ((t_array < fin) | ((t_array == fin) & (fin >= t_end)))
        etsev[mask] = val

    if ke0 <= 0.0:
        return etsev, etsev.copy()

    ce = np.zeros_like(etsev, dtype=float)
    if len(t_array) > 1:
        dt = float(t_array[1] - t_array[0])
        decay = float(np.exp(-ke0 * dt))
        one_minus = 1.0 - decay
        ce[0] = 0.0
        for i in range(1, len(t_array)):
            ce[i] = ce[i - 1] * decay + etsev[i - 1] * one_minus
    return etsev, np.clip(ce, 0.0, None)


# =====================================================================
# MOTOR FISIOLÓGICO PBPK DE SEVOFLURANO (LEROU 2001 + MAPLESON 1998/1996)
# 16 compartimentos en tensiones parciales equivalentes (% vol a 1 atm):
#   0: P_I  (rama inspiratoria, inSEV %)     1: P_Eb (rama espiratoria + fuelle)
#   2: P_Ea (absorbedor CO2)                 3: P_A  (alvéolo + tejido pulmonar, etSEV %)
#   4: P_a  (sangre arterial con shunt)      5: P_riñón
#   6: P_corazón                             7: P_cerebro (Ce Cerebro %)
#   8: P_hígado                              9: P_músculo
#  10: P_conectivo                          11: P_grasa
#  12: P_v_vísceras                         13: P_v_central
#  14: P_v_magro                            15: P_v_grasa
# =====================================================================
def calcular_fisiologia_lerou_2001(peso_kg: float, altura_cm: float, sexo: str, edad: float, farmaco: str = 'Sevoflurano'):
    """
    Calcula biometría y fisiología cardiorrespiratoria en normotermia (37 °C)
    según Lerou & Booij, Br J Anaesth 2001; 86(1):12-28 (Ecs. 22, 28, 43; Tablas 6-7).
    """
    c = INHAL_PBPK_CONSTANTES.get(farmaco, SEVO_PBPK_CONSTANTES)
    fis = c['fisiologia']
    M = max(10.0, float(peso_kg))
    H_cm = max(70.0, float(altura_cm))
    H_m = H_cm / 100.0
    A = max(1.0, float(edad))
    es_hombre = str(sexo).strip().lower() in ('hombre', 'masculino', 'm', 'male')

    # Ec. 22: VO2 (L/min STPD) vía BSA (DuBois)
    bsa = 0.007184 * (M ** 0.425) * (H_cm ** 0.725)
    delta = fis['delta_M'] if es_hombre else fis['delta_F']
    gamma = fis['gamma_M'] if es_hombre else fis['gamma_F']
    num_vo2 = max(15.0, delta - gamma * A)
    den_vo2 = (4.686 + 1.232 * (fis['R_n'] - 0.707)) * 60.0
    vo2_lmin = bsa * (num_vo2 / den_vo2)

    # Ec. 43: Gasto cardíaco Q (L/min)
    q_lmin = vo2_lmin / fis['av_o2_diff']

    # Ec. 28: FRC (L BTPS)
    if es_hombre:
        frc_l = max(0.4, 0.65 * (2.340 * H_m + 0.009 * A - 1.090))
    else:
        frc_l = max(0.4, 0.65 * (2.240 * H_m + 0.001 * A - 1.000))

    # Espacio muerto anatómico (L)
    vd_l = (fis['vd_ml_kg'] * M) / 1000.0

    # MAC ajustada por edad (Mapleson 1996)
    mac_edad = calcular_mac_inhalatorio_mapleson(A, farmaco)

    return {
        'M': M,
        'H_cm': H_cm,
        'edad': A,
        'bsa': bsa,
        'vo2_lmin': vo2_lmin,
        'q_lmin': q_lmin,
        'frc_l': frc_l,
        'vd_l': vd_l,
        'mac_edad': mac_edad
    }


def extraer_tramos_sevo_pbpk(slots_eval, farmaco: str = 'Sevoflurano'):
    """
    Convierte las filas de eventos PBPK de 1 Fármaco en lista de tramos:
    (ini, fin, dial_pct, fgf_lmin, fr_rpm, tv_ml).
    Conserva incluso tramos con dial == 0 para simular lavado controlado.
    """
    c_inh = INHAL_PBPK_CONSTANTES.get(farmaco, SEVO_PBPK_CONSTANTES)
    defs = c_inh['defaults_evento']
    tramos = []
    for s in slots_eval:
        ini = float(s['ini'].value)
        fin = float(s['fin'].value)
        if ini >= fin:
            continue
        dial = max(0.0, min(c_inh['dial_max_pct'], float(s['dosis'].value)))
        fgf = max(0.1, float(s['fgf'].value)) if 'fgf' in s and s['fgf'] is not None else defs['fgf']
        fr = max(4.0, float(s['fr'].value)) if 'fr' in s and s['fr'] is not None else defs['fr']
        tv = max(50.0, float(s['tv'].value)) if 'tv' in s and s['tv'] is not None else defs['tv']
        tramos.append((ini, fin, dial, fgf, fr, tv))
    return tramos


def _construir_matriz_pbpk_sevo(fisiol: dict, dial_pct: float, fgf_lmin: float, fr_rpm: float, tv_ml: float, farmaco: str = 'Sevoflurano'):
    """
    Construye matriz A (16x16) y vector de entrada b (16,) tales que dy/dt = A @ y + b
    para un tramo constante (dial, fgf, fr, tv) en min⁻¹.
    """
    c = INHAL_PBPK_CONSTANTES.get(farmaco, SEVO_PBPK_CONSTANTES)
    circ = c['circuito']
    fis = c['fisiologia']
    tej = c['tejidos']
    san = c['sangre']
    ltb = c['lambda_tb']
    lbg = c['lambda_bg']
    ltg_pulm = c['lambda_tg']['pulmon']

    M = fisiol['M']
    Q = fisiol['q_lmin']
    f_s = fis['f_shunt']
    Q_c = (1.0 - f_s) * Q

    # Ventilación (L/min) y espacio alveolar efectivo (Lerou Ec. 27)
    tv_l = max(0.05, tv_ml / 1000.0)
    vd_eff = min(fisiol['vd_l'], 0.75 * tv_l)
    ve = max(0.5, fr_rpm * tv_l)
    va = max(0.2, fr_rpm * (tv_l - vd_eff))
    v_pulm = tej['pulmon']['v_frac'] * M
    v_a_eff = fisiol['frc_l'] + 0.5 * tv_l * circ['K_ADBS'] + v_pulm * ltg_pulm

    # Vaporizador (Lerou Ec. 10) y circuito circular
    f_vap = max(0.0, min(0.15, dial_pct / 100.0))
    vf_tot = fgf_lmin / max(0.01, (1.0 - f_vap))
    v_recirc = max(0.0, ve - vf_tot)
    v_i_out = vf_tot + v_recirc  # = max(ve, vf_tot)

    V_I = circ['V_I']
    V_Eb = circ['V_Eb']
    V_Ea = circ['V_Ea']

    A = np.zeros((16, 16), dtype=float)
    b = np.zeros(16, dtype=float)

    # 0: P_I (rama inspiratoria -> inSEV %)
    b[0] = (vf_tot / V_I) * dial_pct
    A[0, 0] = -v_i_out / V_I
    A[0, 2] = v_recirc / V_I

    # 1: P_Eb (rama espiratoria + fuelle)
    A[1, 0] = (ve - va) / V_Eb
    A[1, 1] = -ve / V_Eb
    A[1, 3] = va / V_Eb

    # 2: P_Ea (absorbedor CO2)
    if v_recirc > 0.0:
        A[2, 1] = v_recirc / V_Ea
        A[2, 2] = -v_recirc / V_Ea

    # Pesos de los 4 pools venosos en sangre venosa mixta P_vbar
    w_vv = tej['rinon']['q_frac'] + tej['higado']['q_frac']       # 0.55
    w_vc = tej['cerebro']['q_frac'] + tej['corazon']['q_frac']    # 0.21
    w_vm = tej['musculo']['q_frac'] + tej['conectivo']['q_frac']  # 0.19
    w_vg = tej['grasa']['q_frac']                                 # 0.05

    # 3: P_A (alvéolo + tejido pulmonar -> etSEV %)
    A[3, 0] = va / v_a_eff
    A[3, 3] = -(va + Q_c * lbg) / v_a_eff
    A[3, 12] = (Q_c * lbg * w_vv) / v_a_eff
    A[3, 13] = (Q_c * lbg * w_vc) / v_a_eff
    A[3, 14] = (Q_c * lbg * w_vm) / v_a_eff
    A[3, 15] = (Q_c * lbg * w_vg) / v_a_eff

    # 4: P_a (sangre arterial con shunt pulmonar f_s)
    v_bla = san['arterial'] * M
    A[4, 3] = (Q * (1.0 - f_s)) / v_bla
    A[4, 4] = -Q / v_bla
    A[4, 12] = (Q * f_s * w_vv) / v_bla
    A[4, 13] = (Q * f_s * w_vc) / v_bla
    A[4, 14] = (Q * f_s * w_vm) / v_bla
    A[4, 15] = (Q * f_s * w_vg) / v_bla

    # 5..11: 7 tejidos sistémicos (Lerou Tabla 6 + Mapleson 1998 Tabla 3)
    orden_tej = ['rinon', 'corazon', 'cerebro', 'higado', 'musculo', 'conectivo', 'grasa']
    for idx_t, nombre in enumerate(orden_tej, start=5):
        v_j = tej[nombre]['v_frac'] * M
        q_j = tej[nombre]['q_frac'] * Q
        k_j = q_j / (v_j * ltb[nombre])
        A[idx_t, 4] = k_j
        A[idx_t, idx_t] = -k_j

    # 12..15: 4 pools venosos (Lerou Tabla 7)
    # 12: venoso_visceras (riñón [5] + hígado [8])
    v_vv = san['venoso_visceras'] * M
    q_rin = tej['rinon']['q_frac'] * Q
    q_hig = tej['higado']['q_frac'] * Q
    A[12, 5] = q_rin / v_vv
    A[12, 8] = q_hig / v_vv
    A[12, 12] = -(q_rin + q_hig) / v_vv

    # 13: venoso_central (cerebro [7] + corazón [6])
    v_vc = san['venoso_central'] * M
    q_cer = tej['cerebro']['q_frac'] * Q
    q_cor = tej['corazon']['q_frac'] * Q
    A[13, 7] = q_cer / v_vc
    A[13, 6] = q_cor / v_vc
    A[13, 13] = -(q_cer + q_cor) / v_vc

    # 14: venoso_magro (músculo [9] + conectivo [10])
    v_vm = san['venoso_magro'] * M
    q_mus = tej['musculo']['q_frac'] * Q
    q_con = tej['conectivo']['q_frac'] * Q
    A[14, 9] = q_mus / v_vm
    A[14, 10] = q_con / v_vm
    A[14, 14] = -(q_mus + q_con) / v_vm

    # 15: venoso_grasa (grasa [11])
    v_vg = san['venoso_grasa'] * M
    q_gra = tej['grasa']['q_frac'] * Q
    A[15, 11] = q_gra / v_vg
    A[15, 15] = -q_gra / v_vg

    return A, b


def _avanzar_pbpk_paso_exacto(y0: np.ndarray, A: np.ndarray, b: np.ndarray, dt: float, n_steps: int):
    """
    Propagación exacta por exponencial matricial (sistema aumentado 17x17) para
    dy/dt = A @ y + b sobre una malla uniforme de n_steps pasos de tamaño dt.
    Exactitud de máquina y ~10x más rápido que odeint en sistemas rígidos.
    """
    M_aug = np.zeros((17, 17), dtype=float)
    M_aug[:16, :16] = A * dt
    M_aug[:16, 16] = b * dt
    E = expm(M_aug)
    E_A = E[:16, :16]
    E_b = E[:16, 16]

    out = np.empty((n_steps + 1, 16), dtype=float)
    out[0] = y0
    curr = y0.copy()
    for k in range(1, n_steps + 1):
        curr = E_A @ curr + E_b
        out[k] = curr
    return out


def simular_sevoflurano_pbpk_1f(t_array: np.ndarray, tramos_pbpk, peso_kg: float, altura_cm: float, sexo: str, edad: float, farmaco: str = 'Sevoflurano'):
    """
    Simula el modelo PBPK (Lerou 2001; Sevoflurano con partición Mapleson 1998; MAC Mapleson 1996)
    para Sevoflurano, Isoflurano o Desflurano en 1 Fármaco.
    Retorna: (in_arr, et_arr, ce_cerebro_arr, mac_arr, sol_16, fisiol_info).
    """
    c_inh = INHAL_PBPK_CONSTANTES.get(farmaco, SEVO_PBPK_CONSTANTES)
    n_pts = len(t_array)
    fisiol = calcular_fisiologia_lerou_2001(peso_kg, altura_cm, sexo, edad, farmaco=farmaco)
    mac_edad = fisiol['mac_edad']

    if n_pts == 0 or len(tramos_pbpk) == 0:
        ceros = np.zeros(n_pts, dtype=float)
        fisiol['consumo_ml_liq'] = 0.0
        return ceros, ceros.copy(), ceros.copy(), ceros.copy(), np.zeros((n_pts, 16), dtype=float), fisiol

    dt = float(t_array[1] - t_array[0]) if n_pts > 1 else 0.1
    defs = c_inh['defaults_evento']

    # Construir perfil por paso (dial, fgf, fr, tv); si hay varios tramos solapados gana el último en la tabla
    dial_step = np.zeros(n_pts - 1, dtype=float)
    fgf_step = np.full(n_pts - 1, defs['fgf'], dtype=float)
    fr_step = np.full(n_pts - 1, defs['fr'], dtype=float)
    tv_step = np.full(n_pts - 1, defs['tv'], dtype=float)

    t_mid = t_array[:-1] + 0.5 * dt
    last_fgf, last_fr, last_tv = defs['fgf'], defs['fr'], defs['tv']
    last_fin = 0.0
    for ini, fin, dial, fgf, fr, tv in tramos_pbpk:
        mask = (t_mid >= ini) & (t_mid < fin)
        dial_step[mask] = dial
        fgf_step[mask] = fgf
        fr_step[mask] = fr
        tv_step[mask] = tv
        if fin >= last_fin:
            last_fin = fin
            last_fgf, last_fr, last_tv = fgf, fr, tv

    # Después del último tramo, continuar ventilación/flujo con Dial = 0% (lavado)
    if last_fin > 0.0:
        mask_post = t_mid >= last_fin
        fgf_step[mask_post] = last_fgf
        fr_step[mask_post] = last_fr
        tv_step[mask_post] = last_tv

    # Agrupar corridas contiguas con idénticos parámetros para propagar en bloques exactos
    sol = np.zeros((n_pts, 16), dtype=float)
    y_curr = np.zeros(16, dtype=float)
    i = 0
    n_seg = n_pts - 1
    while i < n_seg:
        d_i, f_i, r_i, v_i = dial_step[i], fgf_step[i], fr_step[i], tv_step[i]
        j = i + 1
        while (j < n_seg and dial_step[j] == d_i and fgf_step[j] == f_i
               and fr_step[j] == r_i and tv_step[j] == v_i):
            j += 1
        A_mat, b_vec = _construir_matriz_pbpk_sevo(fisiol, d_i, f_i, r_i, v_i, farmaco=farmaco)
        bloque = _avanzar_pbpk_paso_exacto(y_curr, A_mat, b_vec, dt, j - i)
        sol[i:j + 1] = bloque
        y_curr = bloque[-1]
        i = j

    sol = np.clip(sol, 0.0, None)
    insev_arr = sol[:, 0]
    etsev_arr = sol[:, 3]
    ce_cerebro_arr = sol[:, 7]
    mac_arr = etsev_arr / max(0.05, mac_edad)

    # Consumo total de anestésico líquido (mL) a 22 °C (1 atm)
    f_vap_step = dial_step / 100.0
    vf_ag_lmin = fgf_step * (f_vap_step / np.maximum(0.01, 1.0 - f_vap_step))
    vol_vapor_l = float(np.sum(vf_ag_lmin) * dt)
    fisiol['consumo_ml_liq'] = vol_vapor_l / float(c_inh.get('vapor_l_por_ml_liq', 0.184))

    return insev_arr, etsev_arr, ce_cerebro_arr, mac_arr, sol, fisiol


def proyectar_stop_sevo_pbpk(
    sol_16: np.ndarray,
    t_array: np.ndarray,
    t_actual: float,
    peso: float,
    altura: float,
    sexo: str,
    edad: float,
    dial_stop: float = 0.0,
    fgf_stop: float = 12.0,
    fr_actual: float = 12.0,
    tv_actual: float = 500.0,
    farmaco: str = 'Sevoflurano',
) -> Dict[str, Any]:
    """Proyecta tiempos de despertar cerebral (0.34 y 0.18 MAC + Mapleson 1996) al cerrar el vaporizador."""
    c_inh = INHAL_PBPK_CONSTANTES.get(farmaco, SEVO_PBPK_CONSTANTES)
    mac_edad = calcular_mac_inhalatorio_mapleson(edad, farmaco)
    u50 = round(0.34 * mac_edad, 2)
    u95 = round(0.18 * mac_edad, 2)

    dial_s = max(0.0, min(c_inh['dial_max_pct'], float(dial_stop)))
    fgf_s = max(0.2, float(fgf_stop))
    fr_s = max(4.0, float(fr_actual))
    tv_s = max(50.0, float(tv_actual))

    idx_now = int(np.abs(t_array - t_actual).argmin()) if len(t_array) > 0 else 0
    y_now = np.asarray(sol_16[idx_now], dtype=float).copy()

    if float(y_now[7]) <= 0.0 or np.allclose(y_now, 0.0):
        return {
            "mac_edad": float(mac_edad),
            "umbral_50_ce": float(u50),
            "umbral_95_ce": float(u95),
            "t_despertar_50_min": 0.0,
            "etsev_al_50": 0.0,
            "t_despertar_95_min": 0.0,
            "etsev_al_95": 0.0,
            "dial_stop": dial_s,
            "fgf_stop": fgf_s,
            "fr_rpm": fr_s,
            "vt_ml": tv_s,
        }

    fisiol = calcular_fisiologia_lerou_2001(peso, altura, sexo, edad, farmaco=farmaco)
    dt_fut = 0.2
    n_fut = int(round(720.0 / dt_fut)) + 1
    t_fut = np.linspace(0.0, 720.0, n_fut)

    # Orden correcto de argumentos: (fisiol, dial_pct, fgf_lmin, fr_rpm, tv_ml, farmaco)
    A_s, b_s = _construir_matriz_pbpk_sevo(fisiol, dial_s, fgf_s, fr_s, tv_s, farmaco=farmaco)
    sol_fut = _avanzar_pbpk_paso_exacto(y_now, A_s, b_s, dt_fut, n_fut - 1)
    # Índices exactos: 7 = P_cerebro (CeSEV%), 3 = P_A (etSEV%)
    ce_fut = np.maximum(0.0, sol_fut[:, 7])
    et_fut = np.maximum(0.0, sol_fut[:, 3])

    def _t_bajo(umbral: float):
        if dial_s >= umbral:
            return None, None
        above = np.where(ce_fut >= umbral)[0]
        if len(above) == 0:
            return 0.0, float(et_fut[0])
        last_i = int(above[-1])
        if last_i >= n_fut - 1:
            return None, float(et_fut[-1])
        idx_cross = last_i + 1
        return float(t_fut[idx_cross]), float(et_fut[idx_cross])

    t50, et50 = _t_bajo(u50)
    t95, et95 = _t_bajo(u95)
    return {
        "mac_edad": float(mac_edad),
        "umbral_50_ce": float(u50),
        "umbral_95_ce": float(u95),
        "t_despertar_50_min": t50,
        "etsev_al_50": et50,
        "t_despertar_95_min": t95,
        "etsev_al_95": et95,
        "dial_stop": dial_s,
        "fgf_stop": fgf_s,
        "fr_rpm": fr_s,
        "vt_ml": tv_s,
    }
