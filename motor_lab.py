# =====================================================================
# motor_lab.py — Motor del Laboratorio Dimensional (2D-5D) desacoplado de Jupyter UI
# =====================================================================
import numpy as np
from catalogos import (
    CATALOGO_FARMACOS, PD_CONFIG, INHAL_PBPK_CONSTANTES, SEVO_PBPK_CONSTANTES,
    es_inhalatorio, sigla_inhalatorio, calcular_mac_inhalatorio_mapleson,
    calcular_mac_sevo_mapleson, ordenar_ke0_tpeak, ordenar_por_antiguedad_az, ordenar_az_antiguedad
)
from farmaco_math import FarmacoMatematica, get_pk_params, calcular_ke0_para_tpeak, clean_arr
from sevo_pbpk import resolver_ke0_sevo, calcular_fisiologia_lerou_2001, simular_sevoflurano_pbpk_1f
from motor_1f import evaluar_modelo_pd

# =====================================================================
# CELDA 13 (LAB 1/4): CATÁLOGOS, DEFAULTS Y EVALUADOR N-D DE ISÓBOLAS
# =====================================================================
PALETA = [
    '#1e88e5', '#e53935', '#43a047', '#8e24aa', '#fb8c00',
    '#00acc1', '#6d4c41', '#d81b60', '#3949ab', '#546e7a'
]
ESTILOS = ['-', '--', '-.', ':', '-', '--', '-.', ':', '-', '--']

ENTRADAS_OPTS = [
    'Peso (kg)', 'Edad (años)', 'Altura (cm)', 'Tiempo (min)',
    'Tiempo de corte STOP (min)',
    'Ce fármaco libre', 'Co-agente libre (Prop/Sevo/Opio/Ket)',
    'Ke0 libre (1/min)', 'Tpeak objetivo (min)', 'Dilución (ug/ml)'
]


def _entradas_pares_para_farmaco(farmaco):
    if es_inhalatorio(farmaco):
        sg = sigla_inhalatorio(farmaco)
        lbl_libre = 'etSEV libre (%)' if farmaco == 'Sevoflurano' else f'Ce{sg} libre (%)'
        pares = []
        for opt in ENTRADAS_OPTS:
            if opt in ('Tpeak objetivo (min)', 'Dilución (ug/ml)'):
                continue
            et = lbl_libre if opt == 'Ce fármaco libre' else opt
            pares.append((et, opt))
        return pares
    return [(opt, opt) for opt in ENTRADAS_OPTS]


SALIDAS_ESTATICAS = {'Ke0 (1/min)', 'V1 (L)', 'Cl1 (L/min)', 'k10 (1/min)', 'GC (L/min)', 'CRF (L)'}
SALIDAS_DECAIMIENTO = {
    'Caída 50% Ce post-STOP (min)',
    'Caída 80% Ce post-STOP (min)',
    'Caída < Umbral Ce post-STOP (min)',
    'Caída 50% CeSEV post-STOP (min)',
    'Caída 80% CeSEV post-STOP (min)',
    'Caída < Umbral CeSEV post-STOP (min)',
    'Caída 50% CeISO post-STOP (min)',
    'Caída 80% CeISO post-STOP (min)',
    'Caída < Umbral CeISO post-STOP (min)',
    'Caída 50% CeDES post-STOP (min)',
    'Caída 80% CeDES post-STOP (min)',
    'Caída < Umbral CeDES post-STOP (min)'
}
SALIDA_PD_MARCADA = 'PD: Efecto del modelo marcado'

SALIDAS_ISO_OPTS = [
    'Iso: Requerimiento 95% / BIS40 / PSI25',
    'Iso: Requerimiento 50% / BIS60 / PSI50',
    'Iso: Ancho de Transición (Req95 − Req50)',
    'Iso: Ahorro 95% / BIS40 (%)',
    'Iso: Ahorro 50% / BIS60 (%)',
    'Iso: Aporte Co-agente 95% (%)',
    'Iso: Aporte Co-agente 50% (%)',
    'Iso: Efecto / Prob. Superficie (%)',
    'Iso: EEG Proyectado si Req. 95%',
    'Iso: EEG Proyectado si Req. 50%'
]

_DEMO_ESQUEMAS = {
    'Fentanilo': [
        {'tipo': 'Bolo', 'dosis': 2.0, 'unidad': 'ug/kg', 'ini': 0.0, 'fin': 2.0},
        {'tipo': 'Infusión', 'dosis': 1.0, 'unidad': 'ug/kg/h', 'ini': 2.0, 'fin': 40.0}
    ],
    'Remifentanilo': [
        {'tipo': 'Bolo', 'dosis': 2.0, 'unidad': 'ug/kg', 'ini': 0.0, 'fin': 2.0},
        {'tipo': 'Infusión', 'dosis': 0.25, 'unidad': 'ug/kg/min', 'ini': 2.0, 'fin': 40.0}
    ],
    'Ketamina': [
        {'tipo': 'Bolo', 'dosis': 1.0, 'unidad': 'mg/kg', 'ini': 0.0, 'fin': 2.0},
        {'tipo': 'Infusión', 'dosis': 0.5, 'unidad': 'mg/kg/h', 'ini': 2.0, 'fin': 40.0}
    ],
    'Propofol': [
        {'tipo': 'Bolo', 'dosis': 2.0, 'unidad': 'mg/kg', 'ini': 0.0, 'fin': 1.0},
        {'tipo': 'Infusión', 'dosis': 6.0, 'unidad': 'mg/kg/h', 'ini': 1.0, 'fin': 40.0}
    ],
    'Sevoflurano': [
        {'tipo': 'etSEV', 'dosis': 2.5, 'unidad': '%', 'fgf': 2.0, 'fr': 12.0, 'tv': 500.0, 'ini': 0.0, 'fin': 40.0}
    ],
    'Isoflurano': [
        {'tipo': 'etISO', 'dosis': 1.5, 'unidad': '%', 'fgf': 2.0, 'fr': 12.0, 'tv': 500.0, 'ini': 0.0, 'fin': 40.0}
    ],
    'Desflurano': [
        {'tipo': 'etDES', 'dosis': 6.0, 'unidad': '%', 'fgf': 2.0, 'fr': 12.0, 'tv': 500.0, 'ini': 0.0, 'fin': 40.0}
    ]
}


# --- 1. CATÁLOGOS, FORMATEO DE KE0 Y EVALUADORES VECTORIZADOS ---
def _unidad_conc(farmaco):
    if farmaco == 'Propofol': return 'ug/ml'
    if es_inhalatorio(farmaco): return '%'
    return 'ng/ml'


def _umbral_default(farmaco):
    if farmaco == 'Remifentanilo': return 1.5
    if farmaco == 'Ketamina':      return 500.0
    if farmaco == 'Propofol':      return 1.68
    if farmaco == 'Sevoflurano':   return 0.6
    if farmaco == 'Isoflurano':    return 0.4
    if farmaco == 'Desflurano':    return 2.2
    return 1.0


def _nombre_salida_umbral(farmaco):
    if es_inhalatorio(farmaco):
        return f'Tiempo (min) > Umbral Ce{sigla_inhalatorio(farmaco)} (%)'
    return f"Tiempo (min) > Umbral de Ce ({_unidad_conc(farmaco)})"


def _es_salida_umbral(nom):
    return isinstance(nom, str) and (
        nom.startswith('Tiempo (min) > Umbral de Ce')
        or nom.startswith('Tiempo (min) > Umbral Ce')
    )


def _usa_umbral_ce(nom):
    return _es_salida_umbral(nom) or (
        isinstance(nom, str) and nom.startswith('Caída < Umbral Ce') and nom.endswith('post-STOP (min)')
    )


def _salidas_pk_para_farmaco(farmaco):
    if es_inhalatorio(farmaco):
        sg = sigla_inhalatorio(farmaco)
        return [
            'Ke0 (1/min)', 'GC (L/min)', 'CRF (L)',
            f'Ce{sg}%', f'et{sg}%', 'MAC (Mapleson 1996)', f'in{sg} (%)',
            f'et{sg}% − Ce{sg}%', f'dCe{sg}/dt (%/min)',
            f'Histéresis et{sg}–Ce{sg} (min)', f'Tiempo hasta pico Ce{sg} (min)', f'Ce{sg} final (%)',
            _nombre_salida_umbral(farmaco),
            f'Caída 50% Ce{sg} post-STOP (min)',
            f'Caída 80% Ce{sg} post-STOP (min)',
            f'Caída < Umbral Ce{sg} post-STOP (min)',
            f'Potencia Ce{sg} / C50'
        ]
    u = _unidad_conc(farmaco)
    return [
        'Ke0 (1/min)', 'V1 (L)', 'Cl1 (L/min)', 'k10 (1/min)',
        f'Ce ({u})', f'Cp ({u})', f'Cp − Ce ({u})', f'dCe/dt ({u}/min)',
        'Histéresis (min)', 'Tiempo hasta pico Ce (min)', f'Ce final ({u})',
        _nombre_salida_umbral(farmaco),
        'Caída 50% Ce post-STOP (min)',
        'Caída 80% Ce post-STOP (min)',
        'Caída < Umbral Ce post-STOP (min)',
        'Potencia Ce / C50'
    ]


def _migrar_salida_por_unidad(nom, farmaco):
    """Mantiene seleccionada la misma salida PK al cambiar entre fármacos IV e inhalatorios."""
    if not isinstance(nom, str):
        return nom
    u = _unidad_conc(farmaco)
    if _es_salida_umbral(nom):
        return _nombre_salida_umbral(farmaco)
    nom_base = nom
    for _sg in ('SEV', 'ISO', 'DES'):
        mapa_norm = {
            f'Ce{_sg}%': '__CE__',
            f'et{_sg}%': '__CP__',
            f'in{_sg} (%)': '__IN__',
            f'et{_sg}% − Ce{_sg}%': '__DIFF__',
            f'dCe{_sg}/dt (%/min)': '__DCE__',
            f'Ce{_sg} final (%)': '__CEFIN__',
            f'Histéresis et{_sg}–Ce{_sg} (min)': '__HIST__',
            f'Tiempo hasta pico Ce{_sg} (min)': '__TPICO__',
            f'Caída 50% Ce{_sg} post-STOP (min)': '__C50__',
            f'Caída 80% Ce{_sg} post-STOP (min)': '__C80__',
            f'Caída < Umbral Ce{_sg} post-STOP (min)': '__CUMB__',
            f'Potencia Ce{_sg} / C50': '__POT__',
        }
        if nom in mapa_norm:
            nom_base = mapa_norm[nom]
            break
    if nom_base == nom:
        if nom.startswith('Ce ('): nom_base = '__CE__'
        elif nom.startswith('Cp ('): nom_base = '__CP__'
        elif nom.startswith('Cp − Ce ('): nom_base = '__DIFF__'
        elif nom.startswith('dCe/dt ('): nom_base = '__DCE__'
        elif nom.startswith('Ce final ('): nom_base = '__CEFIN__'
        else:
            nom_base = {
                'Histéresis (min)': '__HIST__',
                'Tiempo hasta pico Ce (min)': '__TPICO__',
                'Caída 50% Ce post-STOP (min)': '__C50__',
                'Caída 80% Ce post-STOP (min)': '__C80__',
                'Caída < Umbral Ce post-STOP (min)': '__CUMB__',
                'Potencia Ce / C50': '__POT__',
            }.get(nom, nom)
    if es_inhalatorio(farmaco):
        sg = sigla_inhalatorio(farmaco)
        mapa_inhal = {
            '__CE__': f'Ce{sg}%',
            '__CP__': f'et{sg}%',
            '__IN__': f'in{sg} (%)',
            '__DIFF__': f'et{sg}% − Ce{sg}%',
            '__DCE__': f'dCe{sg}/dt (%/min)',
            '__CEFIN__': f'Ce{sg} final (%)',
            '__HIST__': f'Histéresis et{sg}–Ce{sg} (min)',
            '__TPICO__': f'Tiempo hasta pico Ce{sg} (min)',
            '__C50__': f'Caída 50% Ce{sg} post-STOP (min)',
            '__C80__': f'Caída 80% Ce{sg} post-STOP (min)',
            '__CUMB__': f'Caída < Umbral Ce{sg} post-STOP (min)',
            '__POT__': f'Potencia Ce{sg} / C50',
        }
        return mapa_inhal.get(nom_base, nom)
    mapa_iv = {
        '__CE__': f'Ce ({u})',
        '__CP__': f'Cp ({u})',
        '__DIFF__': f'Cp − Ce ({u})',
        '__DCE__': f'dCe/dt ({u}/min)',
        '__CEFIN__': f'Ce final ({u})',
        '__HIST__': 'Histéresis (min)',
        '__TPICO__': 'Tiempo hasta pico Ce (min)',
        '__C50__': 'Caída 50% Ce post-STOP (min)',
        '__C80__': 'Caída 80% Ce post-STOP (min)',
        '__CUMB__': 'Caída < Umbral Ce post-STOP (min)',
        '__POT__': 'Potencia Ce / C50',
    }
    return mapa_iv.get(nom_base, nom)


def _aplicar_corte_stop_dicts(ev_dicts, t_stop, extender_infusion=True):
    """Aplica el corte STOP a una lista de eventos (equivalente a on_confirmar_stop_click)."""
    t_corte = max(0.0, float(t_stop))
    copia = [dict(s) for s in ev_dicts]
    if extender_infusion:
        infs = [
            s for s in copia
            if (s['tipo'] == 'Infusión' or str(s['tipo']).startswith('et')) and float(s['dosis']) > 0.0 and float(s['ini']) < float(s['fin'])
        ]
        if infs:
            ultima = max(infs, key=lambda s: float(s['fin']))
            if float(ultima['ini']) < t_corte and float(ultima['fin']) < t_corte:
                ultima['fin'] = t_corte

    out = []
    for s in copia:
        ini_v, fin_v = float(s['ini']), float(s['fin'])
        d_v = float(s['dosis'])
        if s['tipo'] == 'Bolo' and ini_v == fin_v:
            fin_v = ini_v + 0.1
        if d_v <= 0.0 or ini_v >= fin_v or ini_v >= t_corte:
            continue
        if fin_v > t_corte:
            if s['tipo'] == 'Bolo':
                frac = (t_corte - ini_v) / max(0.001, fin_v - ini_v)
                s['dosis'] = d_v * frac
            s['fin'] = t_corte
        else:
            s['fin'] = fin_v
        out.append(s)
    return out


def _resumen_esquema_texto(ev_dicts):
    """Genera una etiqueta compacta y legible de una lista de eventos."""
    partes = []
    for s in ev_dicts:
        d = float(s['dosis'])
        ini, fin = float(s['ini']), float(s['fin'])
        if d <= 0.0 or (s['tipo'] != 'Bolo' and ini >= fin):
            continue
        pref = 'B' if s['tipo'] == 'Bolo' else (s['tipo'] if str(s['tipo']).startswith('et') else 'I')
        partes.append(f"{pref}:{d:g}{s['unidad']}({ini:g}-{fin:g}m)")
    if not partes:
        return 'Sin dosis'
    txt = ' + '.join(partes[:2])
    return txt + (f" +{len(partes)-2}" if len(partes) > 2 else '')


def _obtener_modelos_pd(farmaco):
    cat = CATALOGO_FARMACOS[farmaco]
    return ordenar_por_antiguedad_az(list(dict.fromkeys(
        [m for m in (
            cat.get('modelos_pd', [])
            + cat.get('modelos_pd_adulto', [])
            + cat.get('modelos_pd_pediatrico', [])
            + cat.get('modelos_pd_lab_extra', [])
        ) if m != 'Ninguno']
    )))


PK_DEFAULT_LAB = {
    'Fentanilo':     'Scott 1987 (Fijo)',
    'Remifentanilo': 'Minto 1997 (Masa corporal magra y Edad)',
    'Ketamina':      'Kamp 2020 (Alométrico)',
    'Propofol':      'Schnider 1998 (Edad, Peso, Altura y LBM)',
    'Sevoflurano':   'Equilibrio inmediato (CeSEV% = etSEV%)',
    'Isoflurano':    'Equilibrio inmediato (CeISO% = etISO%)',
    'Desflurano':    'Equilibrio inmediato (CeDES% = etDES%)',
}


def _obtener_opciones_ke0_pares(farmaco, pk_ref=None):
    """
    Retorna lista de tuplas (etiqueta_formateada, clave_interna)
    con formato estricto: 'Ke0 valor_numerico (autor y año)' evaluado al paciente actual.
    """
    if es_inhalatorio(farmaco):
        pares_sevo = [
            (opt.replace('min⁻¹', '1/min'), opt)
            for opt in CATALOGO_FARMACOS[farmaco]['opciones_ke0']
        ]
        pbpk_opt = INHAL_PBPK_CONSTANTES[farmaco]['etiqueta_ke0_pbpk']
        pares_sevo.append((pbpk_opt, pbpk_opt))
        return pares_sevo

    peso, altura, sexo, edad = 70.0, 170.0, 'Masculino', 40.0

    if not pk_ref or pk_ref in ('Ninguno', '—'):
        pk_arriba = None
        if pk_arriba and pk_arriba != 'Ninguno':
            pk_ref = pk_arriba
        else:
            pk_opts_f = [m for m in CATALOGO_FARMACOS[farmaco]['modelos_pk'] if m != 'Ninguno']
            pk_def = PK_DEFAULT_LAB.get(farmaco)
            pk_ref = pk_def if pk_def in pk_opts_f else pk_opts_f[0]

    def _fmt_num(val):
        return f"{val:.4f}" if 0 < val < 0.1 else f"{val:.3f}"

    if farmaco == 'Remifentanilo':
        specs = [
            ('Minto 1997',                 'Minto 1997'),
            ('Anderson 2019',              'Anderson 2019'),
            ('Eleveld 2017',               'Eleveld 2017'),
            ('Ke0 0.720 (Jeleazcov 2008)', 'Jeleazcov 2008'),
            ('Ke0 0.433 (Egan 1996)',      'Egan 1996'),
            ('Ke0 0.120 (Abad 2022)',      'Abad 2022')
        ]
    elif farmaco == 'Fentanilo':
        specs = [
            ('Ke0 0.147 (Scott 1987)',     'Scott 1987'),
            ('Ke0 0.174 (Wiczling 2016)',  'Wiczling 2016'),
            ('Ke0 0.108 (Scott 1985)',     'Scott 1985'),
            ('Ke0 0.105 (Scott 1991)',     'Scott 1991'),
            ('Ke0 0.105 (Bienert 2020)',   'Bienert 2020'),
            ('Tpeak 4 min (Scott 1987)',   'Scott 1987 - Tpeak 4 min'),
            ('Ke0 0.100 (Jeleazcov 2008)', 'Jeleazcov 2008'),
            ('Ke0 0.410 (Cruzat 2024)',    'Cruzat 2024'),
            ('Tpeak 1 min (Cruzat 2024)',  'Cruzat 2024 - Tpeak 1 min')
        ]
    elif farmaco == 'Propofol':
        tp_j_lbl = max(0.15, 0.14 * edad + 2.08)
        specs = [
            ('Eleveld 2018 Arterial',                  'Eleveld 2018 Arterial'),
            ('Eleveld 2018 Venoso',                    'Eleveld 2018 Venoso'),
            ('Ke0 0.20 (White 1999)',                  'White 1999'),
            ('Ke0 0.26 (White 1996)',                  'White 1996'),
            ('Ke0 0.41 (Muñoz-Kataria 2004)',          'Muñoz-Kataria 2004'),
            ('Ke0 0.456 (Schnider 1999)',              'Schnider 1999'),
            ('Ke0 0.56 (Muñoz-Schnider 2004)',         'Muñoz-Schnider 2004'),
            ('Ke0 0.61 (Thomson 2014)',                'Thomson 2014'),
            ('Ke0 0.72 (Coppens-Schuttler 2011)',      'Coppens-Schuttler 2011'),
            ('Ke0 0.79 (Coppens 2011)',                'Coppens 2011'),
            ('Ke0 0.89 (Coppens-Kataria 2011)',        'Coppens-Kataria 2011'),
            ('Ke0 0.91 (Muñoz-Absalom 2004)',          'Muñoz-Absalom 2004'),
            ('Ke0 1.21 (Struys 2000)',                 'Struys 2000'),
            ('Ke0 1.38 (Coppens-Absalom 2011)',        'Coppens-Absalom 2011'),
            ('Ke0 (Jeleazcov 2008)',                   'Jeleazcov 2008'),
            ('Tpeak 1.33 min (Muñoz-Adulto 2004)',     'Muñoz-Adulto 2004 - Tpeak 1.33 min'),
            ('Tpeak 1.69 min (Schnider 1999)',         'Schnider 1999 - Tpeak 1.69 min'),
            ('Tpeak 2.20 min (Muñoz-Pediátrico 2004)', 'Muñoz-Pediátrico 2004 - Tpeak 2.20 min'),
            ('Tpeak (Jeleazcov 2008)',                 f'Jeleazcov 2008 - Tpeak {tp_j_lbl:.2f} min')
        ]
    else:  # Ketamina
        specs = [
            ('Ke0 0.0835 (Olofsen 2022)',       'Olofsen 2022'),
            ('Ke0 0.238 (Navarrete 2025)',      'Navarrete 2025'),
            ('Tpeak 1.83 min (Navarrete 2025)', 'Navarrete 2025 - Tpeak 1.83 min'),
            ('Ke0 0.0568 (Kamp 2021)',          'Kamp 2021'),
            ('Ke0 3.78 (Herd 2008)',            'Herd 2008')
        ]

    pares = []
    for raw_key, autor_anio in specs:
        _, _, _, _, _, ke0_val, _, _, _ = get_pk_params(farmaco, pk_ref, raw_key, peso, altura, sexo, edad)
        etiqueta = f"Ke0 {_fmt_num(ke0_val)} ({autor_anio})"
        pares.append((etiqueta, raw_key))
    return ordenar_ke0_tpeak(pares)


def _etiqueta_ke0_por_clave(farmaco, raw_key, pk_ref=None):
    for et, rk in _obtener_opciones_ke0_pares(farmaco, pk_ref):
        if rk == raw_key:
            return et
    return str(raw_key)


def _obtener_isobologramas(farmaco, filtro_co='Todos'):
    isos = [i for i in CATALOGO_FARMACOS[farmaco]['isobologramas'] if i != 'Ninguno']
    if filtro_co != 'Todos':
        isos = [i for i in isos if i.startswith(filtro_co)]
    return ordenar_az_antiguedad(isos)


def _coagentes_disponibles(farmaco):
    isos = [i for i in CATALOGO_FARMACOS[farmaco]['isobologramas'] if i != 'Ninguno']
    orden = []
    for i in isos:
        co = i.split(' ')[0]
        if co not in orden:
            orden.append(co)
    return ['Todos'] + sorted(orden)


def _evaluar_pd_vectorizado(nombre_pd, farmaco, ce, cp, edad_arr):
    """Delega a evaluar_modelo_pd (motor_1f.py) como fuente única de verdad."""
    return evaluar_modelo_pd(nombre_pd, farmaco, ce, cp, edad_arr)


def _jonkman_remi_iso_ket_vec(ce_remi, target_prob):
    c_r = np.maximum(0.0, np.asarray(ce_remi, dtype=float))
    res = np.full_like(c_r, np.nan, dtype=float)
    y1 = 1.0 / (1.0 + (c_r / 1.24)**8.44)
    y2_0 = 1.0 / (1.0 + (c_r / 0.46)**4.37)
    p0 = 0.61 * y1 + 0.39 * y2_0

    ya_cumple = (p0 >= target_prob)
    res[ya_cumple] = 0.0

    y2_req = (target_prob - 0.61 * y1) / 0.39
    valid = (~ya_cumple) & (c_r > 0.0) & (y2_req > 1e-6) & (y2_req < 1.0 - 1e-6)
    if np.any(valid):
        term = ((1.0 - y2_req[valid]) / y2_req[valid]) ** (1.0 / 4.37)
        c50_2_req = c_r[valid] / term
        c_k = 254.0 * ((c50_2_req / 0.46) - 1.0)
        c_k[(c_k < 0.0) | (c_k > 2500.0)] = np.nan
        res[valid] = c_k
    return res


def _resolver_1d_interpolado(fn_1d, arr_nd):
    a = np.asarray(arr_nd, dtype=float)
    flat = a.ravel()
    if len(flat) == 0 or np.all(np.isnan(flat)):
        return np.full(a.shape, np.nan, dtype=float)
    if len(flat) <= 130:
        return np.asarray(fn_1d(flat), dtype=float).reshape(a.shape)
    lo, hi = float(np.nanmin(flat)), float(np.nanmax(flat))
    if hi <= lo:
        val = float(fn_1d(np.array([lo]))[0])
        return np.full(a.shape, val, dtype=float)
    grid_x = np.linspace(lo, hi, 110)
    grid_y = np.asarray(fn_1d(grid_x), dtype=float)
    valid = ~np.isnan(grid_y)
    if np.sum(valid) < 2:
        return np.full(a.shape, np.nan, dtype=float)
    return np.interp(flat, grid_x[valid], grid_y[valid], left=np.nan, right=np.nan).reshape(a.shape)


def _evaluar_eeg_proyectado(req_arr, ce_arr, farmaco, iso_v, eeg_sel):
    FM = FarmacoMatematica
    is_prop = iso_v.startswith('Propofol')
    is_sevo = iso_v.startswith('Sevoflurano')
    is_fent = iso_v.startswith('Fentanilo')
    is_remi = iso_v.startswith('Remifentanilo')
    req_s = np.asarray(req_arr, dtype=float)
    ce_s  = np.asarray(ce_arr, dtype=float)
    mask_nan = np.isnan(req_s) | np.isnan(ce_s)
    req_c = np.where(mask_nan, 0.0, np.maximum(0.0, req_s))
    ce_c  = np.where(mask_nan, 0.0, np.maximum(0.0, ce_s))

    modo = eeg_sel
    if modo == 'Automático':
        if farmaco == 'Fentanilo' and is_prop:
            if 'Jeleazcov' in iso_v: modo = 'BIS (Jeleazcov 2008)'
            elif 'Bienert' in iso_v: modo = 'BIS (Bienert 2020)'
            else: modo = 'BIS (Wiczling 2016)'
        elif farmaco == 'Fentanilo' and is_remi:
            modo = 'BIS (Jeleazcov 2008)'
        elif farmaco == 'Remifentanilo' and is_fent:
            modo = 'BIS (Jeleazcov 2008)'
        elif farmaco == 'Remifentanilo' and is_prop:
            if 'Jeleazcov' in iso_v: modo = 'BIS (Jeleazcov 2008)'
            elif 'Kuizenga' in iso_v: modo = 'PSI-2 (Kuizenga 2019)'
            else: modo = 'BIS (Bouillon 2004)'
        elif farmaco == 'Remifentanilo' and is_sevo:
            if 'Kuizenga' in iso_v: modo = 'PSI-2 (Kuizenga 2019)'
            elif 'Heyse' in iso_v and 'SE ' in iso_v: modo = 'SE post-Lar. (Heyse 2014)' if 'post' in iso_v else 'SE pre-Lar. (Heyse 2014)'
            elif 'Heyse' in iso_v and 'RE ' in iso_v: modo = 'RE post-Lar. (Heyse 2014)' if 'post' in iso_v else 'RE pre-Lar. (Heyse 2014)'
            elif 'Heyse' in iso_v: modo = 'BIS post-Lar. (Heyse 2014)' if 'post' in iso_v else 'BIS pre-Lar. (Heyse 2014)'
            else: modo = 'BIS (Manyam 2007)'
        elif farmaco == 'Propofol' and is_fent:
            if 'Jeleazcov' in iso_v: modo = 'BIS (Jeleazcov 2008)'
            elif 'Bienert' in iso_v: modo = 'BIS (Bienert 2020)'
            else: modo = 'BIS (Wiczling 2016)'
        elif farmaco == 'Propofol' and is_remi:
            if 'Jeleazcov' in iso_v: modo = 'BIS (Jeleazcov 2008)'
            elif 'Kuizenga' in iso_v: modo = 'PSI-2 (Kuizenga 2019)'
            else: modo = 'BIS (Bouillon 2004)'
        elif farmaco == 'Sevoflurano' and is_remi:
            if 'Kuizenga' in iso_v: modo = 'PSI-2 (Kuizenga 2019)'
            elif 'Heyse' in iso_v and 'SE ' in iso_v: modo = 'SE post-Lar. (Heyse 2014)' if 'post' in iso_v else 'SE pre-Lar. (Heyse 2014)'
            elif 'Heyse' in iso_v and 'RE ' in iso_v: modo = 'RE post-Lar. (Heyse 2014)' if 'post' in iso_v else 'RE pre-Lar. (Heyse 2014)'
            elif 'Heyse' in iso_v: modo = 'BIS post-Lar. (Heyse 2014)' if 'post' in iso_v else 'BIS pre-Lar. (Heyse 2014)'
            else: modo = 'BIS (Manyam 2007)'
        else:
            return np.full_like(req_s, np.nan)

    out = np.full_like(req_s, np.nan)
    if farmaco == 'Fentanilo' and is_prop:
        if 'Jeleazcov' in modo: out = FM.jeleazcov_2008_bis(req_c, 0.0, ce_c)
        elif 'Bienert' in modo: out = FM.bienert_2020_bis(req_c, ce_c)
        elif 'Wiczling' in modo: out = FM.wiczling_2016_bis(req_c, ce_c)
    elif farmaco == 'Fentanilo' and is_remi:
        if 'Jeleazcov' in modo: out = FM.jeleazcov_2008_bis(0.0, req_c, ce_c)
    elif farmaco == 'Remifentanilo' and is_fent:
        if 'Jeleazcov' in modo: out = FM.jeleazcov_2008_bis(0.0, ce_c, req_c)
    elif farmaco == 'Remifentanilo' and is_prop:
        if 'Jeleazcov' in modo: out = FM.jeleazcov_2008_bis(req_c, ce_c, 0.0)
        elif 'Kuizenga' in modo: out = FM.kuizenga_2019_prob(req_c, 'Propofol', 'PSI', ce_c)
        elif 'Bouillon' in modo: out = FM.bouillon_2004_bis(req_c, ce_c)
    elif farmaco == 'Remifentanilo' and is_sevo:
        if 'Kuizenga' in modo: out = FM.kuizenga_2019_prob(req_c, 'Sevoflurano', 'PSI', ce_c)
        elif 'Manyam' in modo: out = 100.0 / (((req_c / 2.37) + (ce_c / 38.02) + 0.52 * (req_c / 2.37) * (ce_c / 38.02))**1.12 + 1.0)
        elif 'Heyse' in modo:
            is_post = 'post' in modo
            if 'SE ' in modo:   e0, gm, c50_r, c50_s = 97.1, 1.87, 16.2, (2.13 if is_post else 1.82)
            elif 'RE ' in modo: e0, gm, c50_r, c50_s = 103.0, 2.08, 18.2, (2.24 if is_post else 1.88)
            else:               e0, gm, c50_r, c50_s = 89.5, 1.88, 27.3, (2.29 if is_post else 1.99)
            out = FM.heyse_2014_prob(req_c, ce_c, e0, c50_s, c50_r, gm)
    elif farmaco == 'Propofol' and is_fent:
        if 'Jeleazcov' in modo: out = FM.jeleazcov_2008_prop_principal_bis(req_c, ce_c, 'Fentanilo')
        elif 'Bienert' in modo: out = FM.bienert_2020_prop_principal_bis(req_c, ce_c)
        elif 'Wiczling' in modo: out = FM.wiczling_2016_prop_principal_bis(req_c, ce_c)
    elif farmaco == 'Propofol' and is_remi:
        if 'Jeleazcov' in modo: out = FM.jeleazcov_2008_prop_principal_bis(req_c, ce_c, 'Remifentanilo')
        elif 'Kuizenga' in modo: out = FM.kuizenga_2019_prop_principal_prob(req_c, ce_c)
        elif 'Bouillon' in modo: out = FM.bouillon_2004_prop_principal_bis(req_c, ce_c)
    elif farmaco == 'Sevoflurano' and is_remi:
        if 'Kuizenga' in modo: out = FM.kuizenga_2019_sevo_principal_prob(req_c, ce_c)
        elif 'Manyam' in modo: out = FM.manyam_2007_sevo_principal_bis(req_c, ce_c)
        elif 'Heyse' in modo:
            is_post = 'post' in modo
            if 'SE ' in modo:   e0, gm, c50_r, c50_s = 97.1, 1.87, 16.2, (2.13 if is_post else 1.82)
            elif 'RE ' in modo: e0, gm, c50_r, c50_s = 103.0, 2.08, 18.2, (2.24 if is_post else 1.88)
            else:               e0, gm, c50_r, c50_s = 89.5, 1.88, 27.3, (2.29 if is_post else 1.99)
            out = FM.heyse_2014_sevo_principal_prob(req_c, ce_c, e0, c50_s, c50_r, gm)

    out = np.asarray(out, dtype=float)
    out[mask_nan] = np.nan
    return out


def evaluar_isobola_nd(iso_v, farmaco, ce_arr, edad_arr, co_arr, salidas_iso_req, eeg_sel='Automático'):
    FM = FarmacoMatematica
    ce = np.maximum(0.0, np.asarray(ce_arr, dtype=float))
    ed = np.asarray(edad_arr, dtype=float)
    co = np.maximum(0.0, np.asarray(co_arr, dtype=float))
    sh = ce.shape

    x95  = np.full(sh, np.nan, dtype=float)
    x50  = np.full(sh, np.nan, dtype=float)
    b95  = np.full(sh, np.nan, dtype=float)
    b50  = np.full(sh, np.nan, dtype=float)
    surf = np.full(sh, np.nan, dtype=float)
    unit = '%' if iso_v.startswith('Sevoflurano') else ('ug/ml' if iso_v.startswith('Propofol') else 'ng/ml')

    necesita_req  = any(s != 'Iso: Efecto / Prob. Superficie (%)' for s in salidas_iso_req)
    necesita_surf = ('Iso: Efecto / Prob. Superficie (%)' in salidas_iso_req)

    if farmaco == 'Fentanilo':
        if 'Smith 1994' in iso_v:
            if 'LOC' in iso_v:
                b50 = np.maximum(1.0, 4.9 - 0.09 * (ed - 20.0))
                b95 = b50 * (5.4 / 3.3)
                fr  = (0.50 * ce) / (0.75 + ce)
            else:
                b50 = np.full(sh, 15.2); b95 = np.full(sh, 27.4)
                fr  = (0.95 * (ce**1.4)) / (0.63**1.4 + ce**1.4)
            if necesita_req:
                x50 = b50 * (1.0 - fr); x95 = b95 * (1.0 - fr)
            if necesita_surf:
                u50 = np.clip(b50 * (1.0 - fr), 1e-5, None)
                rat = np.clip((b95 * (1.0 - fr)) / u50, 1.01, None)
                gm  = np.log(19.0) / np.log(rat)
                surf = ((co**gm) / (co**gm + u50**gm)) * 100.0
        elif 'Kazama 1998' in iso_v:
            ef_map = {
                '↓ FC 15%': 'Disminución FC 15%', '↓ FC 30%': 'Disminución FC 30%',
                '↓ PAS 15%': 'Disminución PAS 15%', '↓ PAS 30%': 'Disminución PAS 30%',
                '↓ PAS 40%': 'Disminución PAS 40%', 'No Movimiento': 'Respuesta Somática',
                'No ↑ PAS 15%': 'Supresión Aumento PAS 15%'
            }
            ef = next((v for k, v in ef_map.items() if k in iso_v), 'Respuesta Somática')
            if necesita_req:
                x95 = FM.kazama_1998_iso_cprop(ce, 0.95, ef)
                x50 = FM.kazama_1998_iso_cprop(ce, 0.50, ef)
                b95 = np.full(sh, float(FM.kazama_1998_iso_cprop(0.0, 0.95, ef)))
                b50 = np.full(sh, float(FM.kazama_1998_iso_cprop(0.0, 0.50, ef)))
            if necesita_surf:
                surf = FM.kazama_1998_prob(co, ce, ef, True)
        elif 'Katoh' in iso_v:
            ef = 'LOC 1998' if 'LOC' in iso_v else ('Somática 1998' if '1998' in iso_v else ('Somática 1999' if 'Movimiento' in iso_v else 'Simpática 1999'))
            v50 = 0.62 if 'LOC' in iso_v else (1.84 if ef == 'Somática 1998' else (1.85 if ef == 'Somática 1999' else 4.15))
            v95 = 0.71 if 'LOC' in iso_v else (2.21 if ef == 'Somática 1998' else (2.28 if ef == 'Somática 1999' else 6.26))
            if necesita_req:
                x95 = FM.katoh_iso_csevo(ce, 0.95, ef)
                x50 = FM.katoh_iso_csevo(ce, 0.50, ef)
                b95 = np.full(sh, v95); b50 = np.full(sh, v50)
            if necesita_surf:
                surf = FM.katoh_prob(co, ce, ef, True)
        elif 'Vereecke 2013' in iso_v:
            is_mov = 'Movimiento' in iso_v
            c50_f, c50_s, gm, gm_o = (2.07, 1.73, 6.40, 0.931) if is_mov else (0.43, 4.60, 6.40, 0.931)
            if necesita_req:
                x95 = FM.vereecke_iso_cs(ce, c50_s, c50_f, gm_o, gm, 0.95)
                x50 = FM.vereecke_iso_cs(ce, c50_s, c50_f, gm_o, gm, 0.50)
                b95 = np.full(sh, (19.0**(1.0 / gm)) * c50_s); b50 = np.full(sh, c50_s)
            if necesita_surf:
                surf = FM.vereecke_prob(co, ce, c50_s, c50_f, gm_o, gm, True)
        elif 'Wang 2026' in iso_v:
            c50_m = 9.77 if 'Propofol' in iso_v else 4.29
            if necesita_req:
                x95 = _resolver_1d_interpolado(lambda v: FM.wang_2026_iso_cm(v, c50_m, 0.95), ce)
                x50 = _resolver_1d_interpolado(lambda v: FM.wang_2026_iso_cm(v, c50_m, 0.50), ce)
                b95 = np.full(sh, float(FM.wang_2026_iso_cm(0.0, c50_m, 0.95)))
                b50 = np.full(sh, c50_m)
            if necesita_surf:
                surf = FM.wang_2026_prob(co, ce, c50_m, True)
        elif 'Jeleazcov 2008' in iso_v:
            if 'Remifentanilo' in iso_v:
                if necesita_req:
                    x95 = FM.jeleazcov_2008_iso_opioide_opioide(ce, 40.0, 'Fentanilo')
                    x50 = FM.jeleazcov_2008_iso_opioide_opioide(ce, 60.0, 'Fentanilo')
                    b95 = np.full(sh, float(FM.jeleazcov_2008_iso_opioide_opioide(0.0, 40.0, 'Fentanilo')))
                    b50 = np.full(sh, float(FM.jeleazcov_2008_iso_opioide_opioide(0.0, 60.0, 'Fentanilo')))
                if necesita_surf:
                    surf = FM.jeleazcov_2008_bis(0.0, co, ce)
            else:
                if necesita_req:
                    x95 = FM.jeleazcov_2008_iso_cprop(ce, 40.0, 'Fentanilo')
                    x50 = FM.jeleazcov_2008_iso_cprop(ce, 60.0, 'Fentanilo')
                    b95 = np.full(sh, float(FM.jeleazcov_2008_iso_cprop(0.0, 40.0, 'Fentanilo')))
                    b50 = np.full(sh, float(FM.jeleazcov_2008_iso_cprop(0.0, 60.0, 'Fentanilo')))
                if necesita_surf:
                    surf = FM.jeleazcov_2008_bis(co, 0.0, ce)
        elif 'Wiczling 2016' in iso_v:
            if necesita_req:
                x95 = FM.wiczling_2016_iso_cprop(ce, 40.0)
                x50 = FM.wiczling_2016_iso_cprop(ce, 60.0)
                b95 = np.full(sh, float(FM.wiczling_2016_iso_cprop(0.0, 40.0)))
                b50 = np.full(sh, float(FM.wiczling_2016_iso_cprop(0.0, 60.0)))
            if necesita_surf:
                surf = FM.wiczling_2016_bis(co, ce)
        elif 'Bienert 2020' in iso_v:
            if necesita_req:
                x95 = FM.bienert_2020_iso_cprop(ce, 40.0)
                x50 = FM.bienert_2020_iso_cprop(ce, 60.0)
                b95 = np.full(sh, float(FM.bienert_2020_iso_cprop(0.0, 40.0)))
                b50 = np.full(sh, float(FM.bienert_2020_iso_cprop(0.0, 60.0)))
            if necesita_surf:
                surf = FM.bienert_2020_bis(co, ce)

    elif farmaco == 'Remifentanilo':
        if 'Kuizenga 2019' in iso_v:
            f_s = 'Propofol' if 'Propofol' in iso_v else 'Sevoflurano'
            if necesita_req:
                x95 = FM.kuizenga_2019_iso_c(f_s, 'PSI', ce, 25.0)
                x50 = FM.kuizenga_2019_iso_c(f_s, 'PSI', ce, 50.0)
                b95 = np.full(sh, float(FM.kuizenga_2019_iso_c(f_s, 'PSI', 0.0, 25.0)))
                b50 = np.full(sh, float(FM.kuizenga_2019_iso_c(f_s, 'PSI', 0.0, 50.0)))
            if necesita_surf:
                surf = FM.kuizenga_2019_prob(co, f_s, 'PSI', ce)
        elif 'Manyam 2006' in iso_v:
            pm = {
                '≤ 1': (7.30, 7.84, 0.23, 3.94), '≥ 4': (4.19, 4.25, 0.28, 0.58),
                'mecanico': (3.82, 2.43, 0.54, 1.27), 'termico': (3.38, 1.32, 0.55, 3.47),
                'electrico': (3.27, 0.97, 0.088, 1.09), 'Laringoscopia': (3.70, 2.36, 0.54, 1.22)
            }
            b0, b1, b2, b3 = next((v for k, v in pm.items() if k in iso_v), pm['≤ 1'])
            if necesita_req:
                x95 = FM.manyam_iso_cs(ce, b0, b1, b2, b3, 0.95)
                x50 = FM.manyam_iso_cs(ce, b0, b1, b2, b3, 0.50)
                b95 = np.full(sh, (b0 + 2.9444) / b1); b50 = np.full(sh, b0 / b1)
            if necesita_surf:
                surf = FM.manyam_prob(co, ce, b0, b1, b2, b3, True)
        elif 'Manyam 2007' in iso_v:
            ec_s, ec_r, alp, n = 2.37, 38.02, 0.52, 1.12
            if necesita_req:
                x95 = FM.greco_iso_cs(ce, ec_s, ec_r, alp, n, 0.40, invert=True)
                x50 = FM.greco_iso_cs(ce, ec_s, ec_r, alp, n, 0.60, invert=True)
                b95 = np.full(sh, ec_s * ((100.0 / 40.0 - 1.0)**(1.0 / n)))
                b50 = np.full(sh, ec_s * ((100.0 / 60.0 - 1.0)**(1.0 / n)))
            if necesita_surf:
                surf = FM.greco_prob(co, ce, ec_s, ec_r, alp, n, invert=True, as_percent=True)
        elif 'Heyse 2014' in iso_v:
            if 'BIS' in iso_v:   e0, gm, c50_r, c50_s = 89.5, 1.88, 27.3, (2.29 if 'post' in iso_v else 1.99)
            elif 'SE ' in iso_v: e0, gm, c50_r, c50_s = 97.1, 1.87, 16.2, (2.13 if 'post' in iso_v else 1.82)
            else:                e0, gm, c50_r, c50_s = 103.0, 2.08, 18.2, (2.24 if 'post' in iso_v else 1.88)
            if necesita_req:
                x95 = FM.heyse_2014_iso_csevo(ce, 40.0, e0, c50_s, c50_r, gm)
                x50 = FM.heyse_2014_iso_csevo(ce, 60.0, e0, c50_s, c50_r, gm)
                b95 = np.full(sh, float(FM.heyse_2014_iso_csevo(0.0, 40.0, e0, c50_s, c50_r, gm)))
                b50 = np.full(sh, float(FM.heyse_2014_iso_csevo(0.0, 60.0, e0, c50_s, c50_r, gm)))
            if necesita_surf:
                surf = FM.heyse_2014_prob(co, ce, e0, c50_s, c50_r, gm)
        elif 'Bouillon 2004' in iso_v:
            if 'BIS' in iso_v:
                if necesita_req:
                    x95 = FM.bouillon_2004_bis_iso_cprop(ce, 40.0)
                    x50 = FM.bouillon_2004_bis_iso_cprop(ce, 60.0)
                    b95 = np.full(sh, float(FM.bouillon_2004_bis_iso_cprop(0.0, 40.0)))
                    b50 = np.full(sh, float(FM.bouillon_2004_bis_iso_cprop(0.0, 60.0)))
                if necesita_surf:
                    surf = FM.bouillon_2004_bis(co, ce)
            else:
                ef = 'LOC' if 'LOC' in iso_v else 'Laringoscopia'
                if necesita_req:
                    x95 = FM.bouillon_2004_iso_cprop(ce, 0.95, ef)
                    x50 = FM.bouillon_2004_iso_cprop(ce, 0.50, ef)
                    b95 = np.full(sh, float(FM.bouillon_2004_iso_cprop(0.0, 0.95, ef)))
                    b50 = np.full(sh, float(FM.bouillon_2004_iso_cprop(0.0, 0.50, ef)))
                if necesita_surf:
                    surf = FM.bouillon_2004_prob(co, ce, ef, True)
        elif 'Jeleazcov 2008' in iso_v:
            if 'Fentanilo' in iso_v:
                if necesita_req:
                    x95 = FM.jeleazcov_2008_iso_opioide_opioide(ce, 40.0, 'Remifentanilo')
                    x50 = FM.jeleazcov_2008_iso_opioide_opioide(ce, 60.0, 'Remifentanilo')
                    b95 = np.full(sh, float(FM.jeleazcov_2008_iso_opioide_opioide(0.0, 40.0, 'Remifentanilo')))
                    b50 = np.full(sh, float(FM.jeleazcov_2008_iso_opioide_opioide(0.0, 60.0, 'Remifentanilo')))
                if necesita_surf:
                    surf = FM.jeleazcov_2008_bis(0.0, ce, co)
            else:
                if necesita_req:
                    x95 = FM.jeleazcov_2008_iso_cprop(ce, 40.0, 'Remifentanilo')
                    x50 = FM.jeleazcov_2008_iso_cprop(ce, 60.0, 'Remifentanilo')
                    b95 = np.full(sh, float(FM.jeleazcov_2008_iso_cprop(0.0, 40.0, 'Remifentanilo')))
                    b50 = np.full(sh, float(FM.jeleazcov_2008_iso_cprop(0.0, 60.0, 'Remifentanilo')))
                if necesita_surf:
                    surf = FM.jeleazcov_2008_bis(co, ce, 0.0)
        elif 'Jonkman 2018' in iso_v:
            if necesita_req:
                x95 = _jonkman_remi_iso_ket_vec(ce, 0.50)
                x50 = _jonkman_remi_iso_ket_vec(ce, 0.80)
            if necesita_surf:
                surf = FM.jonkman_remi_principal_prob(co, ce, True)
        elif 'Kern 2004' in iso_v or 'Johnson' in iso_v:
            is_prop = 'Propofol' in iso_v
            is_wak = ('≥ 2' in iso_v or '≥ 4' in iso_v)
            if is_prop:
                if '≤ 3' in iso_v or '≥ 4' in iso_v: ec_s, ec_r, alp, n = 1.8, 12.5, 5.1, 3.76
                elif 'Laringoscopia' in iso_v:       ec_s, ec_r, alp, n = 5.60, 48.9, 33.2, 2.2
                elif 'Mecanico' in iso_v:            ec_s, ec_r, alp, n = 4.16, 8.84, 8.2, 8.34
                elif 'Electrico' in iso_v:           ec_s, ec_r, alp, n = 4.57, 21.3, 14.7, 6.0
                elif '≤ 1' in iso_v:                 ec_s, ec_r, alp, n = 2.2, 33.1, 3.6, 5.0
                else:                                ec_s, ec_r, alp, n = 2.2, 33.1, 3.6, 5.0
            else:
                if 'mecanico' in iso_v.lower():      ec_s, ec_r, alp, n = 0.89, 1.2, 0.8, 3.1
                else:                                ec_s, ec_r, alp, n = 0.78, 50.2, 12.4, 4.4
            if necesita_req:
                k95 = (5.0 / 95.0)**(1.0 / n) if is_wak else (95.0 / 5.0)**(1.0 / n)
                x95 = FM.greco_iso_cs(ce, ec_s, ec_r, alp, n, 0.95, is_wak)
                x50 = FM.greco_iso_cs(ce, ec_s, ec_r, alp, n, 0.50, is_wak)
                b95 = np.full(sh, ec_s * k95); b50 = np.full(sh, ec_s)
            if necesita_surf:
                surf = FM.greco_prob(co, ce, ec_s, ec_r, alp, n, is_wak, True)

    elif farmaco == 'Ketamina':
        if 'Jonkman 2018' in iso_v:
            if necesita_req:
                x95 = _resolver_1d_interpolado(lambda v: FM.jonkman_keta_principal_iso_remi(v, 0.50), ce)
                x50 = _resolver_1d_interpolado(lambda v: FM.jonkman_keta_principal_iso_remi(v, 0.80), ce)
                b95 = np.full(sh, float(FM.jonkman_keta_principal_iso_remi(0.0, 0.50)))
                b50 = np.full(sh, float(FM.jonkman_keta_principal_iso_remi(0.0, 0.80)))
            if necesita_surf:
                surf = FM.jonkman_keta_principal_prob(co, ce, True)
        elif 'Shen 2026' in iso_v:
            if necesita_req:
                x95 = FM.shen_2026_iso_cx(ce, 0.95, 'prop')
                x50 = FM.shen_2026_iso_cx(ce, 0.50, 'prop')
                b95 = np.full(sh, float(FM.shen_2026_iso_cx(0.0, 0.95, 'prop')))
                b50 = np.full(sh, float(FM.shen_2026_iso_cx(0.0, 0.50, 'prop')))
            if necesita_surf:
                surf = FM.shen_2026_prob(co, ce, True)
        elif 'Hui 1995' in iso_v:
            ef = 'Tolerancia al Estímulo Eléctrico' if 'Eléctrico' in iso_v else 'LOC'
            if necesita_req:
                x95 = FM.hui_1995_iso_cx(ce, 0.95, ef, 'prop')
                x50 = FM.hui_1995_iso_cx(ce, 0.50, ef, 'prop')
                b95 = np.full(sh, float(FM.hui_1995_iso_cx(0.0, 0.95, ef, 'prop')))
                b50 = np.full(sh, float(FM.hui_1995_iso_cx(0.0, 0.50, ef, 'prop')))
            if necesita_surf:
                surf = FM.hui_1995_prob(co, ce, ef, True)
        elif 'Coulter 2014' in iso_v:
            ef = 'Electrico' if ('Electrico' in iso_v or 'Eléctrico' in iso_v) else 'CHWSS'
            if necesita_req:
                x95 = FM.coulter_2014_iso_cx(ce, 0.95, ef, 'prop')
                x50 = FM.coulter_2014_iso_cx(ce, 0.50, ef, 'prop')
                b95 = np.full(sh, float(FM.coulter_2014_iso_cx(0.0, 0.95, ef, 'prop')))
                b50 = np.full(sh, float(FM.coulter_2014_iso_cx(0.0, 0.50, ef, 'prop')))
            if necesita_surf:
                surf = FM.coulter_2014_prob(co, ce, ef, True)
        elif 'Hamp 2018' in iso_v:
            if necesita_req:
                x50 = FM.hamp_2018_iso_csevo(ce, 0.50)
                b50 = np.full(sh, 2.2)

    elif farmaco == 'Propofol':
        if 'Smith 1994' in iso_v:
            ef = 'LOC' if 'LOC' in iso_v else 'No Movimiento'
            if necesita_req:
                x95 = FM.smith_1994_prop_principal_iso_fent(ce, 0.95, ed, ef)
                x50 = FM.smith_1994_prop_principal_iso_fent(ce, 0.50, ed, ef)
            if necesita_surf:
                surf = FM.smith_1994_prop_principal_prob(co, ce, ed, ef, True)
        elif 'Kazama 1998' in iso_v:
            ef_map = {
                '↓ FC 15%': 'Disminución FC 15%', '↓ FC 30%': 'Disminución FC 30%',
                '↓ PAS 15%': 'Disminución PAS 15%', '↓ PAS 30%': 'Disminución PAS 30%',
                '↓ PAS 40%': 'Disminución PAS 40%', 'No Movimiento': 'Respuesta Somática',
                'No ↑ PAS 15%': 'Supresión Aumento PAS 15%'
            }
            ef = next((v for k, v in ef_map.items() if k in iso_v), 'Respuesta Somática')
            if necesita_req:
                x95 = FM.kazama_1998_prop_principal_iso_fent(ce, 0.95, ef)
                x50 = FM.kazama_1998_prop_principal_iso_fent(ce, 0.50, ef)
                b95 = np.full(sh, float(FM.kazama_1998_prop_principal_iso_fent(0.0, 0.95, ef)))
                b50 = np.full(sh, float(FM.kazama_1998_prop_principal_iso_fent(0.0, 0.50, ef)))
            if necesita_surf:
                surf = FM.kazama_1998_prop_principal_prob(co, ce, ef, True)
        elif 'Wang 2026' in iso_v:
            if 'Sevoflurano' in iso_v:
                if necesita_req:
                    x95 = _resolver_1d_interpolado(lambda v: FM.wang_2026_prop_principal_iso_sevo(v, 0.95), ce)
                    x50 = _resolver_1d_interpolado(lambda v: FM.wang_2026_prop_principal_iso_sevo(v, 0.50), ce)
                    b95 = np.full(sh, float(FM.wang_2026_prop_principal_iso_sevo(0.0, 0.95)))
                    b50 = np.full(sh, float(FM.wang_2026_prop_principal_iso_sevo(0.0, 0.50)))
                if necesita_surf:
                    surf = FM.wang_2026_prop_principal_sevo_prob(co, ce, True)
            else:
                if necesita_req:
                    x95 = _resolver_1d_interpolado(lambda v: FM.wang_2026_prop_principal_iso_fent(v, 0.95), ce)
                    x50 = _resolver_1d_interpolado(lambda v: FM.wang_2026_prop_principal_iso_fent(v, 0.50), ce)
                    b95 = np.full(sh, float(FM.wang_2026_prop_principal_iso_fent(0.0, 0.95)))
                    b50 = np.full(sh, float(FM.wang_2026_prop_principal_iso_fent(0.0, 0.50)))
                if necesita_surf:
                    surf = FM.wang_2026_prop_principal_prob(co, ce, True)
        elif 'Wiczling 2016' in iso_v:
            if necesita_req:
                x95 = FM.wiczling_2016_prop_principal_iso_fent(ce, 40.0)
                x50 = FM.wiczling_2016_prop_principal_iso_fent(ce, 60.0)
                b95 = np.full(sh, float(FM.wiczling_2016_prop_principal_iso_fent(0.0, 40.0)))
                b50 = np.full(sh, float(FM.wiczling_2016_prop_principal_iso_fent(0.0, 60.0)))
            if necesita_surf:
                surf = FM.wiczling_2016_prop_principal_bis(co, ce)
        elif 'Bienert 2020' in iso_v:
            if necesita_req:
                x95 = FM.bienert_2020_prop_principal_iso_fent(ce, 40.0)
                x50 = FM.bienert_2020_prop_principal_iso_fent(ce, 60.0)
                b95 = np.full(sh, float(FM.bienert_2020_prop_principal_iso_fent(0.0, 40.0)))
                b50 = np.full(sh, float(FM.bienert_2020_prop_principal_iso_fent(0.0, 60.0)))
            if necesita_surf:
                surf = FM.bienert_2020_prop_principal_bis(co, ce)
        elif 'Jeleazcov 2008' in iso_v:
            co_opio = 'Remifentanilo' if 'Remifentanilo' in iso_v else 'Fentanilo'
            if necesita_req:
                x95 = FM.jeleazcov_2008_prop_principal_iso_opioide(ce, 40.0, co_opio)
                x50 = FM.jeleazcov_2008_prop_principal_iso_opioide(ce, 60.0, co_opio)
                b95 = np.full(sh, float(FM.jeleazcov_2008_prop_principal_iso_opioide(0.0, 40.0, co_opio)))
                b50 = np.full(sh, float(FM.jeleazcov_2008_prop_principal_iso_opioide(0.0, 60.0, co_opio)))
            if necesita_surf:
                surf = FM.jeleazcov_2008_prop_principal_bis(co, ce, co_opio)
        elif 'Bouillon 2004' in iso_v:
            if 'BIS' in iso_v:
                if necesita_req:
                    x95 = FM.bouillon_2004_prop_principal_bis_iso_remi(ce, 40.0)
                    x50 = FM.bouillon_2004_prop_principal_bis_iso_remi(ce, 60.0)
                    b95 = np.full(sh, float(FM.bouillon_2004_prop_principal_bis_iso_remi(0.0, 40.0)))
                    b50 = np.full(sh, float(FM.bouillon_2004_prop_principal_bis_iso_remi(0.0, 60.0)))
                if necesita_surf:
                    surf = FM.bouillon_2004_prop_principal_bis(co, ce)
            else:
                ef = 'LOC' if 'LOC' in iso_v else 'Laringoscopia'
                if necesita_req:
                    x95 = FM.bouillon_2004_prop_principal_iso_remi(ce, 0.95, ef)
                    x50 = FM.bouillon_2004_prop_principal_iso_remi(ce, 0.50, ef)
                if necesita_surf:
                    surf = FM.bouillon_2004_prop_principal_prob(co, ce, ef, True)
        elif 'Kuizenga 2019' in iso_v:
            if necesita_req:
                x95 = FM.kuizenga_2019_prop_principal_iso_remi(ce, 25.0)
                x50 = FM.kuizenga_2019_prop_principal_iso_remi(ce, 50.0)
            if necesita_surf:
                surf = FM.kuizenga_2019_prop_principal_prob(co, ce)
        elif 'Kern 2004' in iso_v or 'Johnson' in iso_v:
            is_wak = ('≥ 2' in iso_v or '≥ 4' in iso_v)
            if '≤ 3' in iso_v or '≥ 4' in iso_v: ec_p, ec_r, alp, n = 1.8, 12.5, 5.1, 3.76
            elif 'Laringoscopia' in iso_v:       ec_p, ec_r, alp, n = 5.60, 48.9, 33.2, 2.2
            elif 'Mecanico' in iso_v:            ec_p, ec_r, alp, n = 4.16, 8.84, 8.2, 8.34
            elif 'Electrico' in iso_v:           ec_p, ec_r, alp, n = 4.57, 21.3, 14.7, 6.0
            elif '≤ 1' in iso_v:                 ec_p, ec_r, alp, n = 2.2, 33.1, 3.6, 5.0
            else:                                ec_p, ec_r, alp, n = 2.2, 33.1, 3.6, 5.0
            if necesita_req:
                k95 = (5.0 / 95.0)**(1.0 / n) if is_wak else (95.0 / 5.0)**(1.0 / n)
                x95 = FM.greco_prop_principal_iso_co(ce, ec_r, ec_p, alp, n, 0.95, is_wak)
                x50 = FM.greco_prop_principal_iso_co(ce, ec_r, ec_p, alp, n, 0.50, is_wak)
                b95 = np.full(sh, ec_r * k95); b50 = np.full(sh, ec_r)
            if necesita_surf:
                surf = FM.greco_prop_principal_prob(co, ce, ec_r, ec_p, alp, n, is_wak, True)
        elif 'Shen 2026' in iso_v:
            if necesita_req:
                x95 = FM.shen_2026_prop_principal_iso_ket(ce, 0.95)
                x50 = FM.shen_2026_prop_principal_iso_ket(ce, 0.50)
            if necesita_surf:
                surf = FM.shen_2026_prop_principal_prob(co, ce, True)
        elif 'Hui 1995' in iso_v:
            ef = 'Tolerancia al Estímulo Eléctrico' if 'Eléctrico' in iso_v else 'LOC'
            if necesita_req:
                x95 = FM.hui_1995_prop_principal_iso_ket(ce, 0.95, ef)
                x50 = FM.hui_1995_prop_principal_iso_ket(ce, 0.50, ef)
                b95 = np.full(sh, float(FM.hui_1995_prop_principal_iso_ket(0.0, 0.95, ef)))
                b50 = np.full(sh, float(FM.hui_1995_prop_principal_iso_ket(0.0, 0.50, ef)))
            if necesita_surf:
                surf = FM.hui_1995_prop_principal_prob(co, ce, ef, True)
        elif 'Coulter 2014' in iso_v:
            ef = 'Electrico' if ('Electrico' in iso_v or 'Eléctrico' in iso_v) else 'CHWSS'
            if necesita_req:
                x95 = FM.coulter_2014_prop_principal_iso_ket(ce, 0.95, ef)
                x50 = FM.coulter_2014_prop_principal_iso_ket(ce, 0.50, ef)
                b95 = np.full(sh, float(FM.coulter_2014_prop_principal_iso_ket(0.0, 0.95, ef)))
                b50 = np.full(sh, float(FM.coulter_2014_prop_principal_iso_ket(0.0, 0.50, ef)))
            if necesita_surf:
                surf = FM.coulter_2014_prop_principal_prob(co, ce, ef, True)

    elif farmaco == 'Sevoflurano':
        low = iso_v.lower()
        if 'Katoh' in iso_v:
            ef = 'LOC 1998' if 'LOC' in iso_v else ('Somática 1998' if '1998' in iso_v else ('Somática 1999' if 'Movimiento' in iso_v else 'Simpática 1999'))
            if necesita_req:
                x95 = FM.katoh_sevo_principal_iso_fent(ce, 0.95, ef)
                x50 = FM.katoh_sevo_principal_iso_fent(ce, 0.50, ef)
            if necesita_surf:
                surf = FM.katoh_sevo_principal_prob(co, ce, ef, True)
        elif 'Vereecke 2013' in iso_v:
            is_mov = 'Movimiento' in iso_v
            c50_f, c50_s, gm, gmo = (2.07, 1.73, 6.40, 0.931) if is_mov else (0.43, 4.60, 6.40, 0.931)
            if necesita_req:
                x95 = FM.vereecke_sevo_principal_iso_fent(ce, c50_s, c50_f, gmo, gm, 0.95)
                x50 = FM.vereecke_sevo_principal_iso_fent(ce, c50_s, c50_f, gmo, gm, 0.50)
            if necesita_surf:
                surf = FM.vereecke_sevo_principal_prob(co, ce, c50_s, c50_f, gmo, gm, True)
        elif 'Wang 2026' in iso_v:
            is_prop = 'Propofol' in iso_v
            if is_prop:
                if necesita_req:
                    x95 = _resolver_1d_interpolado(lambda v: FM.wang_2026_sevo_principal_iso_prop(v, 0.95), ce)
                    x50 = _resolver_1d_interpolado(lambda v: FM.wang_2026_sevo_principal_iso_prop(v, 0.50), ce)
                    b95 = np.full(sh, float(FM.wang_2026_sevo_principal_iso_prop(0.0, 0.95)))
                    b50 = np.full(sh, float(FM.wang_2026_sevo_principal_iso_prop(0.0, 0.50)))
                if necesita_surf:
                    surf = FM.wang_2026_sevo_principal_prop_prob(co, ce, True)
            else:
                if necesita_req:
                    x95 = _resolver_1d_interpolado(lambda v: FM.wang_2026_sevo_principal_iso_fent(v, 0.95), ce)
                    x50 = _resolver_1d_interpolado(lambda v: FM.wang_2026_sevo_principal_iso_fent(v, 0.50), ce)
                    b95 = np.full(sh, float(FM.wang_2026_sevo_principal_iso_fent(0.0, 0.95)))
                    b50 = np.full(sh, float(FM.wang_2026_sevo_principal_iso_fent(0.0, 0.50)))
                if necesita_surf:
                    surf = FM.wang_2026_sevo_principal_fent_prob(co, ce, True)
        elif 'Hannivoort 2016' in iso_v:
            is_prop = 'Propofol' in iso_v
            is_nsri = 'NSRI' in iso_v
            if is_prop:
                if necesita_req:
                    x95 = FM.hannivoort_2016_sevo_principal_iso_prop(ce, 0.95)
                    x50 = FM.hannivoort_2016_sevo_principal_iso_prop(ce, 0.50)
                    b95 = np.full(sh, float(FM.hannivoort_2016_sevo_principal_iso_prop(0.0, 0.95)))
                    b50 = np.full(sh, float(FM.hannivoort_2016_sevo_principal_iso_prop(0.0, 0.50)))
                if necesita_surf:
                    surf = FM.hannivoort_2016_sevo_principal_prop_nsri(co, ce) if is_nsri else FM.hannivoort_2016_sevo_principal_prop_ptol(co, ce, True)
            else:
                if necesita_req:
                    x95 = FM.hannivoort_2016_sevo_principal_iso_remi(ce, 0.95)
                    x50 = FM.hannivoort_2016_sevo_principal_iso_remi(ce, 0.50)
                if necesita_surf:
                    surf = FM.hannivoort_2016_sevo_principal_remi_nsri(co, ce) if is_nsri else FM.hannivoort_2016_sevo_principal_remi_ptol(co, ce, True)
        elif 'Manyam 2006' in iso_v:
            if '≤ 1' in iso_v: b0, b1, b2, b3 = 7.30, 7.84, 0.23, 3.94
            elif '≥ 4' in iso_v: b0, b1, b2, b3 = 4.19, 4.25, 0.28, 0.58
            elif 'mecán' in low or 'mecan' in low: b0, b1, b2, b3 = 3.82, 2.43, 0.54, 1.27
            elif 'térm' in low or 'term' in low: b0, b1, b2, b3 = 3.38, 1.32, 0.55, 3.47
            elif 'eléctr' in low or 'electr' in low: b0, b1, b2, b3 = 3.27, 0.97, 0.088, 1.09
            else: b0, b1, b2, b3 = 3.70, 2.36, 0.54, 1.22
            if necesita_req:
                x95 = FM.manyam_sevo_principal_iso_remi(ce, b0, b1, b2, b3, 0.95)
                x50 = FM.manyam_sevo_principal_iso_remi(ce, b0, b1, b2, b3, 0.50)
                b95 = np.full(sh, float(FM.manyam_sevo_principal_iso_remi(0.0, b0, b1, b2, b3, 0.95)))
                b50 = np.full(sh, float(FM.manyam_sevo_principal_iso_remi(0.0, b0, b1, b2, b3, 0.50)))
            if necesita_surf:
                surf = FM.manyam_sevo_principal_prob(co, ce, b0, b1, b2, b3, True)
        elif 'Manyam 2007' in iso_v and 'BIS' in iso_v:
            if necesita_req:
                x95 = FM.manyam_2007_sevo_principal_bis_iso_remi(ce, 40.0)
                x50 = FM.manyam_2007_sevo_principal_bis_iso_remi(ce, 60.0)
                b95 = np.full(sh, float(FM.manyam_2007_sevo_principal_bis_iso_remi(0.0, 40.0)))
                b50 = np.full(sh, float(FM.manyam_2007_sevo_principal_bis_iso_remi(0.0, 60.0)))
            if necesita_surf:
                surf = FM.manyam_2007_sevo_principal_bis(co, ce)
        elif 'Johnson' in iso_v:
            is_w = '≥ 2' in iso_v
            if 'mecán' in low or 'mecan' in low: ec_s, ec_r, alp, n = 0.89, 1.2, 0.8, 3.1
            else: ec_s, ec_r, alp, n = 0.78, 50.2, 12.4, 4.4
            if necesita_req:
                x95 = FM.greco_sevo_principal_iso_co(ce, ec_r, ec_s, alp, n, 0.95, is_w)
                x50 = FM.greco_sevo_principal_iso_co(ce, ec_r, ec_s, alp, n, 0.50, is_w)
                b95 = np.full(sh, float(FM.greco_sevo_principal_iso_co(0.0, ec_r, ec_s, alp, n, 0.95, is_w)))
                b50 = np.full(sh, float(FM.greco_sevo_principal_iso_co(0.0, ec_r, ec_s, alp, n, 0.50, is_w)))
            if necesita_surf:
                surf = FM.greco_sevo_principal_prob(co, ce, ec_r, ec_s, alp, n, is_w, True)
        elif 'Heyse 2014' in iso_v:
            if 'BIS' in iso_v: e0, gm, c50_r, c50_s = 89.5, 1.88, 27.3, (2.29 if 'post' in iso_v else 1.99)
            elif 'SE ' in iso_v: e0, gm, c50_r, c50_s = 97.1, 1.87, 16.2, (2.13 if 'post' in iso_v else 1.82)
            else: e0, gm, c50_r, c50_s = 103.0, 2.08, 18.2, (2.24 if 'post' in iso_v else 1.88)
            if necesita_req:
                x95 = FM.heyse_2014_sevo_principal_iso_remi(ce, 40.0, e0, c50_s, c50_r, gm)
                x50 = FM.heyse_2014_sevo_principal_iso_remi(ce, 60.0, e0, c50_s, c50_r, gm)
                b95 = np.full(sh, float(FM.heyse_2014_sevo_principal_iso_remi(0.0, 40.0, e0, c50_s, c50_r, gm)))
                b50 = np.full(sh, float(FM.heyse_2014_sevo_principal_iso_remi(0.0, 60.0, e0, c50_s, c50_r, gm)))
            if necesita_surf:
                surf = FM.heyse_2014_sevo_principal_prob(co, ce, e0, c50_s, c50_r, gm)
        elif 'Kuizenga 2019' in iso_v:
            if necesita_req:
                x95 = FM.kuizenga_2019_sevo_principal_iso_remi(ce, 25.0)
                x50 = FM.kuizenga_2019_sevo_principal_iso_remi(ce, 50.0)
            if necesita_surf:
                surf = FM.kuizenga_2019_sevo_principal_prob(co, ce)

    with np.errstate(all='ignore'):
        ah95 = np.where((b95 > 0) & (~np.isnan(b95)), (1.0 - x95 / b95) * 100.0, np.nan)
        ah50 = np.where((b50 > 0) & (~np.isnan(b50)), (1.0 - x50 / b50) * 100.0, np.nan)

    out_iso = {
        '_unit': unit,
        'Iso: Requerimiento 95% / BIS40 / PSI25': x95,
        'Iso: Requerimiento 50% / BIS60 / PSI50': x50,
        'Iso: Ancho de Transición (Req95 − Req50)': x95 - x50,
        'Iso: Ahorro 95% / BIS40 (%)': ah95,
        'Iso: Ahorro 50% / BIS60 (%)': ah50,
        'Iso: Aporte Co-agente 95% (%)': np.clip(100.0 - ah95, 0.0, 100.0),
        'Iso: Aporte Co-agente 50% (%)': np.clip(100.0 - ah50, 0.0, 100.0),
        'Iso: Efecto / Prob. Superficie (%)': surf
    }
    if 'Iso: EEG Proyectado si Req. 95%' in salidas_iso_req:
        out_iso['Iso: EEG Proyectado si Req. 95%'] = _evaluar_eeg_proyectado(x95, ce, farmaco, iso_v, eeg_sel)
    if 'Iso: EEG Proyectado si Req. 50%' in salidas_iso_req:
        out_iso['Iso: EEG Proyectado si Req. 50%'] = _evaluar_eeg_proyectado(x50, ce, farmaco, iso_v, eeg_sel)
    return out_iso


def _etiqueta_eje_entrada(var, farmaco, unidad_iso='', align_stop=False):
    if var == 'Tiempo (min)' and align_stop:
        return 'Tiempo post-STOP (min)'
    if var == 'Ce fármaco libre':
        if farmaco == 'Sevoflurano':
            return 'etSEV libre (%)'
        if es_inhalatorio(farmaco):
            return f'Ce{sigla_inhalatorio(farmaco)} libre (%)'
        return f"Ce {farmaco} libre ({_unidad_conc(farmaco)})"
    if var == 'Co-agente libre (Prop/Sevo/Opio/Ket)':
        return f"Co-agente libre ({unidad_iso})" if unidad_iso else var
    return var


def _etiqueta_eje_salida(nom, unidad_iso='', umbral_ce=None, unidad_farm='ng/ml', norm_stop=False):
    if _es_salida_umbral(nom) and umbral_ce is not None:
        lbl_c = next((f'Ce{s}' for s in ('SEV', 'ISO', 'DES') if f'Ce{s}' in str(nom)), 'Ce')
        return f"Tiempo (min) > {lbl_c} {umbral_ce:g} {unidad_farm}"
    if isinstance(nom, str) and nom.startswith('Caída < Umbral Ce') and nom.endswith('post-STOP (min)') and umbral_ce is not None:
        return f"Caída < {umbral_ce:g} {unidad_farm} post-STOP (min)"
    if norm_stop and isinstance(nom, str) and (nom.startswith('Ce (') or nom.startswith('Cp (') or nom in ('CeSEV%', 'etSEV%', 'CeISO%', 'etISO%', 'CeDES%', 'etDES%')):
        return f"{nom.split(' (')[0]} (% respecto al corte STOP)"
    if nom == SALIDA_PD_MARCADA:
        return 'Efecto PD'
    if nom.startswith('PD: '):
        base = nom[4:]
        if base in PD_CONFIG:
            return f"{base.split(' (')[0]} [{PD_CONFIG[base]['lbl']}]"
        return base
    if nom.startswith('Iso: '):
        base = nom[5:]
        if unidad_iso and ('Requerimiento' in base or 'Ancho' in base):
            return f"{base} ({unidad_iso})"
        return base
    return nom


# =====================================================================
# CELDA 14 (LAB 2/4): MOTOR CINÉTICO MULTIDIMENSIONAL (RK4 POR TRAMOS)
# =====================================================================
SALIDAS_SOLO_DINAMICAS = {
    'Cp − Ce (ng/ml)', 'Cp − Ce (ug/ml)', 'Cp − Ce (%)',
    'etSEV% − CeSEV%', 'etISO% − CeISO%', 'etDES% − CeDES%',
    'dCe/dt (ng/ml/min)', 'dCe/dt (ug/ml/min)', 'dCe/dt (%/min)',
    'dCeSEV/dt (%/min)', 'dCeISO/dt (%/min)', 'dCeDES/dt (%/min)',
    'Histéresis (min)', 'Histéresis etSEV–CeSEV (min)',
    'Histéresis etISO–CeISO (min)', 'Histéresis etDES–CeDES (min)',
    'Tiempo hasta pico Ce (min)', 'Tiempo hasta pico CeSEV (min)',
    'Tiempo hasta pico CeISO (min)', 'Tiempo hasta pico CeDES (min)'
}


def _slots_a_dicts(slots):
    res = []
    for s in slots:
        d_item = {
            'tipo': s['tipo'].value, 'dosis': float(s['dosis'].value),
            'unidad': s['unidad'].value, 'ini': float(s['ini'].value), 'fin': float(s['fin'].value)
        }
        if s.get('fgf') is not None:
            d_item['fgf'] = float(s['fgf'].value)
            d_item['fr']  = float(s['fr'].value)
            d_item['tv']  = float(s['tv'].value)
        res.append(d_item)
    return res


def _construir_eventos_vec(eventos_dict, peso_g, dil_g, factor_g=None):
    eventos = []
    f_mult = np.maximum(0.0, factor_g) if factor_g is not None else None
    for s in eventos_dict:
        tipo, d, u = s['tipo'], float(s['dosis']), s['unidad']
        ini, fin = float(s['ini']), float(s['fin'])
        if tipo == 'Bolo' and ini == fin:
            fin = ini + 0.1
        if ini >= fin or d <= 0:
            continue
        dur = max(0.001, fin - ini)
        if str(tipo).startswith('et') or u == '%':
            tasa = np.full_like(peso_g, d, dtype=float)
        elif tipo == 'Bolo':
            if u == 'ug': masa = np.full_like(peso_g, d, dtype=float)
            elif u == 'mg': masa = np.full_like(peso_g, d * 1000.0, dtype=float)
            elif u == 'ug/kg': masa = d * peso_g
            elif u == 'mg/kg': masa = d * 1000.0 * peso_g
            elif u == 'ml': masa = d * dil_g
            else: continue
            tasa = masa / dur
        else:
            if u == 'ug/min': tasa = np.full_like(peso_g, d, dtype=float)
            elif u == 'mg/min': tasa = np.full_like(peso_g, d * 1000.0, dtype=float)
            elif u == 'ug/kg/min': tasa = d * peso_g
            elif u == 'ug/kg/h': tasa = (d * peso_g) / 60.0
            elif u == 'mg/kg/h': tasa = (d * 1000.0 * peso_g) / 60.0
            elif u == 'ml/h': tasa = (d * dil_g) / 60.0
            elif u == 'gotas/min': tasa = (d / 20.0) * dil_g
            elif u == 'microgotas/min': tasa = (d / 60.0) * dil_g
            else: continue
        if f_mult is not None:
            tasa = tasa * f_mult
        eventos.append((ini, fin, tasa))
    return eventos


def _interpolar_tiempo(t_src, arr_src, t_dst, t_offset=None, left_val=None):
    flat = arr_src.reshape(len(t_src), -1)
    out = np.empty((len(t_dst), flat.shape[1]), dtype=float)
    if t_offset is None:
        for j in range(flat.shape[1]):
            out[:, j] = np.interp(t_dst, t_src, flat[:, j], left=left_val)
    else:
        off_flat = np.asarray(t_offset, dtype=float).ravel()
        for j in range(flat.shape[1]):
            out[:, j] = np.interp(t_dst + off_flat[j], t_src, flat[:, j], left=left_val)
    return out.reshape((len(t_dst),) + arr_src.shape[1:])


def _construir_malla_temporal(eventos, t_fin, max_rate, extra_cuts=None, t_wash_start=None):
    """
    Construye una malla temporal por tramos alineada exactamente con inicios/fines de eventos
    y tiempos de corte STOP, optimizando pasos en la cola de lavado post-STOP.
    """
    dt_estable = min(0.08, 0.40 / max(max_rate, 1.0))
    dt_wash = min(0.35, 0.80 / max(max_rate, 1.0))
    cortes = {0.0, float(t_fin)}
    for ini, fin, _ in eventos:
        if 0.0 < ini < t_fin: cortes.add(float(ini))
        if 0.0 < fin < t_fin: cortes.add(float(fin))
    if extra_cuts is not None:
        for c in extra_cuts:
            cf = float(c)
            if np.isfinite(cf) and 0.0 < cf < t_fin:
                cortes.add(cf)
    if t_wash_start is not None and 0.0 < float(t_wash_start) < t_fin:
        cortes.add(float(t_wash_start))
    cortes = sorted(cortes)

    tramos = []
    pasos_tot = 0
    for a, b in zip(cortes[:-1], cortes[1:]):
        dur = b - a
        if dur <= 1e-9:
            continue
        en_lavado = (t_wash_start is not None) and (a >= float(t_wash_start) - 1e-9)
        if en_lavado:
            n_seg = max(2, int(np.ceil(dur / dt_wash)))
        else:
            es_tramo_corto = (dur <= 0.5)
            dt_obj = min(dt_estable, dur / 6.0) if es_tramo_corto else dt_estable
            n_seg = max(4 if es_tramo_corto else 2, int(np.ceil(dur / dt_obj)))
        tramos.append((a, b, n_seg))
        pasos_tot += n_seg

    if pasos_tot > 16000:
        escala = 16000.0 / float(pasos_tot)
        tramos = [(a, b, max(2, int(np.ceil(n * escala)))) for a, b, n in tramos]

    return tramos


def _guardar_conc_out(dest, ce_a, cp_a, diff_a, dce_a, ce_fin_a, key_umb, t_umb_a, pot_a):
    """Registra salidas de concentración en ng/ml, ug/ml y nomenclatura inhalatoria (SEV/ISO/DES)."""
    for u_k in ('ng/ml', 'ug/ml', '%'):
        dest[f'Ce ({u_k})'] = ce_a
        dest[f'Cp ({u_k})'] = cp_a
        dest[f'Cp − Ce ({u_k})'] = diff_a
        dest[f'dCe/dt ({u_k}/min)'] = dce_a
        dest[f'Ce final ({u_k})'] = ce_fin_a
    for _sg in ('SEV', 'ISO', 'DES'):
        dest[f'Ce{_sg}%'] = ce_a
        dest[f'et{_sg}%'] = cp_a
        dest[f'et{_sg}% − Ce{_sg}%'] = diff_a
        dest[f'dCe{_sg}/dt (%/min)'] = dce_a
        dest[f'Ce{_sg} final (%)'] = ce_fin_a
        dest[f'Tiempo (min) > Umbral Ce{_sg} (%)'] = t_umb_a
        dest[f'Potencia Ce{_sg} / C50'] = pot_a
    dest[key_umb] = t_umb_a
    dest['Potencia Ce / C50'] = pot_a


def evaluar_escenario(
    item, ejes_lista, salidas_req, t_sim_default,
    co_fijo=1.5, eeg_sel='Automático', umbral_ce=1.5,
    align_stop=False, norm_stop=False
):
    farmaco  = item['farmaco']
    mod_pk   = item['modelo_pk']
    ke0_str  = item['ke0_str']
    pd_item  = item.get('pd_model', None)
    iso_item = item.get('iso_model', None)
    c50_val  = max(1e-4, float(item['c50']))
    ev_dicts = item['eventos']
    dil_def  = float(item['dilucion'])
    t_stop_item = item.get('t_stop', None)
    sexo     = item.get('sexo', 'Masculino')
    escala_conc = 0.001 if farmaco == 'Propofol' else 1.0

    nombres_ejes = [nom for nom, _ in ejes_lista]
    if ('Ke0 libre (1/min)' in nombres_ejes) and ('Tpeak objetivo (min)' in nombres_ejes):
        return {
            '_error': 'No combines "Ke0 libre (1/min)" y "Tpeak objetivo (min)" en dos ejes distintos '
                      'porque ambos definen Ke0. Selecciona solo uno de los dos.'
        }

    time_pos, t_vals = None, None
    non_time_axes = []
    for pos, (nombre, vals) in enumerate(ejes_lista):
        if nombre == 'Tiempo (min)':
            time_pos = pos
            t_vals = np.asarray(vals, dtype=float)
        else:
            non_time_axes.append((nombre, np.asarray(vals, dtype=float)))

    sin_no_tiempo = (len(non_time_axes) == 0)
    if sin_no_tiempo:
        nt_shape = (1,)
        mallas_nt = {}
    else:
        grids = np.meshgrid(*[v for _, v in non_time_axes], indexing='ij')
        nt_shape = grids[0].shape
        mallas_nt = {nom: g for (nom, _), g in zip(non_time_axes, grids)}

    peso_g = mallas_nt.get('Peso (kg)', np.full(nt_shape, float(item.get('peso', 70.0)), dtype=float))
    alt_g  = mallas_nt.get('Altura (cm)', np.full(nt_shape, float(item.get('altura', 170.0)), dtype=float))
    edad_g = mallas_nt.get('Edad (años)', np.full(nt_shape, float(item.get('edad', 40.0)), dtype=float))
    dil_g  = mallas_nt.get('Dilución (ug/ml)', np.full(nt_shape, dil_def, dtype=float))
    fac_g  = mallas_nt.get('Factor de dosis (×)', None)
    tstop_ax = mallas_nt.get('Tiempo de corte STOP (min)', None)
    ce_lib = next(
        (mallas_nt[k] for k in (
            'Ce fármaco libre', 'etSEV libre (%)', 'CeSEV libre (%)',
            'etISO libre (%)', 'CeISO libre (%)', 'etDES libre (%)', 'CeDES libre (%)',
            'Ce fármaco libre (ng/ml)'
        ) if k in mallas_nt),
        None
    )
    co_lib = mallas_nt.get(
        'Co-agente libre (Prop/Sevo/Opio/Ket)',
        mallas_nt.get('Co-agente libre (Prop/Sevo/Ket)', np.full(nt_shape, float(co_fijo), dtype=float))
    )
    ke0_ov = mallas_nt.get('Ke0 libre (1/min)', None)
    tp_ov  = mallas_nt.get('Tpeak objetivo (min)', None)

    usa_ce_libre = (ce_lib is not None)
    if usa_ce_libre:
        if (fac_g is not None) or (tstop_ax is not None):
            return {
                '_error': 'No combines "Ce fármaco libre" con "Factor de dosis (×)" o "Tiempo de corte STOP (min)" '
                          'porque con Ce libre no se simulan dosis en el tiempo.'
            }
        incomp = [
            s for s in salidas_req
            if (s in SALIDAS_SOLO_DINAMICAS or s in SALIDAS_DECAIMIENTO or _es_salida_umbral(s))
        ]
        if incomp:
            return {
                '_error': f'Con concentración libre no se simulan dosis en el tiempo, por lo que '
                          f'"{incomp[0]}" no aplica (saldría en 0).\n'
                          f'Cambia el eje a "Tiempo (min)" o elige una salida basada en concentración, PD o Isobolograma.'
            }

    def _expandir_estatico(arr):
        if time_pos is None:
            return arr
        if sin_no_tiempo:
            return np.full((len(t_vals),), arr.ravel()[0], dtype=arr.dtype)
        return np.repeat(np.expand_dims(arr, axis=time_pos), len(t_vals), axis=time_pos)

    out = {}
    necesita_pk_params = (not usa_ce_libre) or any(s in SALIDAS_ESTATICAS for s in salidas_req)
    valid_dyn = None
    ce_eval_delay = None

    necesita_bis_delay = any(
        (s_req in ('PD: BIS con delay (Eleveld 2018)', 'PD: BIS con delay (Eleveld 2018 / Edad)'))
        or (s_req == SALIDA_PD_MARCADA and pd_item in ('BIS con delay (Eleveld 2018)', 'BIS con delay (Eleveld 2018 / Edad)'))
        for s_req in salidas_req
    )

    es_sevo = es_inhalatorio(farmaco)
    sg_inhal = sigla_inhalatorio(farmaco) if es_sevo else 'SEV'
    c_inhal = INHAL_PBPK_CONSTANTES.get(farmaco, SEVO_PBPK_CONSTANTES)
    es_sevo_ke0_pbpk = es_sevo and ('PBPK' in str(ke0_str or '') or 'fisiológico' in str(ke0_str or '').lower())
    es_sevo_pbpk = es_sevo and (('PBPK' in str(mod_pk or '')) or es_sevo_ke0_pbpk)
    insev_eval = None

    if necesita_pk_params:
        k10_raw = np.full(nt_shape, np.nan if es_sevo else 0.0, dtype=float)
        k12_raw = np.full(nt_shape, np.nan if es_sevo else 0.0, dtype=float)
        k21_raw = np.full(nt_shape, np.nan if es_sevo else 0.0, dtype=float)
        k13_raw = np.full(nt_shape, np.nan if es_sevo else 0.0, dtype=float)
        k31_raw = np.full(nt_shape, np.nan if es_sevo else 0.0, dtype=float)
        ke0_raw = np.zeros(nt_shape, dtype=float)
        V1_raw  = np.full(nt_shape, np.nan if es_sevo else 0.0, dtype=float)
        V2_raw  = np.full(nt_shape, np.nan if es_sevo else 0.0, dtype=float)
        V3_raw  = np.full(nt_shape, np.nan if es_sevo else 0.0, dtype=float)

        gc_raw  = np.full(nt_shape, np.nan, dtype=float)
        crf_raw = np.full(nt_shape, np.nan, dtype=float)
        if es_sevo:
            if ke0_ov is not None:
                ke0_raw = np.asarray(ke0_ov, dtype=float).copy()
            else:
                ke0_raw = np.full(nt_shape, resolver_ke0_sevo(ke0_str), dtype=float)
            it_f = np.nditer(peso_g, flags=['multi_index'])
            while not it_f.finished:
                idx_f = it_f.multi_index
                fisiol = calcular_fisiologia_lerou_2001(
                    float(peso_g[idx_f]), float(alt_g[idx_f]), sexo, float(edad_g[idx_f]),
                    farmaco=farmaco
                )
                gc_raw[idx_f]  = float(fisiol['q_lmin'])
                crf_raw[idx_f] = float(fisiol['frc_l'])
                it_f.iternext()
        else:
            it = np.nditer(peso_g, flags=['multi_index'])
            while not it.finished:
                idx = it.multi_index
                # Modo académico puro: ecuaciones PK sin recortes ni pisos artificiales
                pk_k10, pk_k12, pk_k21, pk_k13, pk_k31, pk_ke0, pk_V1, pk_V2, pk_V3 = get_pk_params(
                    farmaco, mod_pk, ke0_str,
                    float(peso_g[idx]), float(alt_g[idx]), sexo, float(edad_g[idx]),
                    aplicar_restricciones=False
                )
                k10_raw[idx], k12_raw[idx], k21_raw[idx] = pk_k10, pk_k12, pk_k21
                k13_raw[idx], k31_raw[idx] = pk_k13, pk_k31
                V1_raw[idx], V2_raw[idx], V3_raw[idx] = pk_V1, pk_V2, pk_V3

                if tp_ov is not None:
                    ke0_raw[idx] = calcular_ke0_para_tpeak(
                        pk_k10, pk_k12, pk_k21, pk_k13, pk_k31,
                        max(0.15, float(tp_ov[idx])), default_ke0=np.nan
                    )
                elif ke0_ov is not None:
                    ke0_raw[idx] = float(ke0_ov[idx])
                else:
                    ke0_raw[idx] = pk_ke0
                it.iternext()

        out['Ke0 (1/min)'] = _expandir_estatico(ke0_raw)
        out['V1 (L)']      = _expandir_estatico(V1_raw)
        with np.errstate(all='ignore'):
            out['Cl1 (L/min)'] = _expandir_estatico(k10_raw * V1_raw)
        out['k10 (1/min)'] = _expandir_estatico(k10_raw)
        out['GC (L/min)']  = _expandir_estatico(gc_raw)
        out['CRF (L)']     = _expandir_estatico(crf_raw)

    necesita_din = any(s not in SALIDAS_ESTATICAS for s in salidas_req)
    if not necesita_din:
        return out

    key_umbral = next((s for s in salidas_req if _es_salida_umbral(s)), _nombre_salida_umbral(farmaco))
    umbral_val = max(0.0, float(umbral_ce))

    if usa_ce_libre:
        ce_eval = _expandir_estatico(ce_lib)
        cp_eval = ce_eval
        zeros_eval = np.zeros_like(ce_eval)
        out['Histéresis (min)']              = zeros_eval
        out['Tiempo hasta pico Ce (min)']    = zeros_eval
        for _sg in ('SEV', 'ISO', 'DES'):
            out[f'Histéresis et{_sg}–Ce{_sg} (min)']  = zeros_eval
            out[f'Tiempo hasta pico Ce{_sg} (min)'] = zeros_eval
        for k_dec in SALIDAS_DECAIMIENTO:
            out[k_dec] = np.full_like(ce_eval, np.nan)
        _guardar_conc_out(
            out, ce_eval, cp_eval, zeros_eval, zeros_eval,
            ce_eval, key_umbral, zeros_eval, ce_eval / c50_val
        )
    else:
        usa_tstop_axis = (tstop_ax is not None)
        ev_dicts_use = [dict(s) for s in ev_dicts]
        if usa_tstop_axis:
            t_stop_max_ax = float(np.max(tstop_ax))
            infs = [
                s for s in ev_dicts_use
                if (s['tipo'] == 'Infusión' or str(s['tipo']).startswith('et')) and float(s['dosis']) > 0.0 and float(s['ini']) < float(s['fin'])
            ]
            if infs:
                ultima = max(infs, key=lambda s: float(s['fin']))
                if float(ultima['ini']) < t_stop_max_ax and float(ultima['fin']) < t_stop_max_ax:
                    ultima['fin'] = t_stop_max_ax

        eventos = _construir_eventos_vec(ev_dicts_use, peso_g, dil_g, factor_g=fac_g)
        if not eventos:
            return None

        necesita_decay = any(s in SALIDAS_DECAIMIENTO for s in salidas_req)
        necesita_stop_ref = usa_tstop_axis or (t_stop_item is not None) or align_stop or norm_stop or necesita_decay

        if usa_tstop_axis:
            t_stop_eff = np.maximum(0.0, tstop_ax)
        elif t_stop_item is not None:
            t_stop_eff = np.full(nt_shape, max(0.0, float(t_stop_item)), dtype=float)
        else:
            t_fin_ev = max(fin for _, fin, _ in eventos)
            t_stop_eff = np.full(nt_shape, float(t_fin_ev), dtype=float)

        # Enmascarar solo los puntos donde el modelo crudo colapsa (V <= 0, k < 0 o singularidad)
        with np.errstate(all='ignore'):
            if es_sevo:
                valid_dyn = np.isfinite(ke0_raw) & (ke0_raw >= 0.0) & (ke0_raw <= 250.0)
            else:
                rates_raw = k10_raw + k12_raw + k13_raw + k21_raw + k31_raw
                valid_dyn = (
                    np.isfinite(V1_raw) & (V1_raw > 1e-4)
                    & np.isfinite(V2_raw) & (V2_raw >= 0.0)
                    & np.isfinite(V3_raw) & (V3_raw >= 0.0)
                    & np.isfinite(k10_raw) & (k10_raw >= 0.0)
                    & np.isfinite(k12_raw) & (k12_raw >= 0.0)
                    & np.isfinite(k21_raw) & (k21_raw >= 0.0)
                    & np.isfinite(k13_raw) & (k13_raw >= 0.0)
                    & np.isfinite(k31_raw) & (k31_raw >= 0.0)
                    & np.isfinite(ke0_raw) & (ke0_raw > 0.0)
                    & np.isfinite(rates_raw) & (rates_raw <= 250.0)
                )

        if not np.any(valid_dyn):
            nan_full = np.full_like(_expandir_estatico(V1_raw), np.nan, dtype=float)
            ce_eval = nan_full.copy()
            cp_eval = nan_full.copy()
            out['Histéresis (min)']              = nan_full.copy()
            out['Tiempo hasta pico Ce (min)']    = nan_full.copy()
            for _sg in ('SEV', 'ISO', 'DES'):
                out[f'Histéresis et{_sg}–Ce{_sg} (min)']  = nan_full.copy()
                out[f'Tiempo hasta pico Ce{_sg} (min)'] = nan_full.copy()
            for k_dec in SALIDAS_DECAIMIENTO:
                out[k_dec] = nan_full.copy()
            _guardar_conc_out(
                out, ce_eval, cp_eval, nan_full.copy(), nan_full.copy(),
                nan_full.copy(), key_umbral, nan_full.copy(), nan_full.copy()
            )
        elif es_sevo_pbpk:
            # --- SOLVER PBPK LEROU-MAPLESON 2001 EN MALLA N-D ---
            guardar_t = (time_pos is not None)
            t_stop_max = float(np.max(t_stop_eff)) if necesita_stop_ref else 0.0
            if guardar_t:
                t_max_eje = max(1.0, float(np.max(t_vals)))
                t_fin_metricas = (t_stop_max + t_max_eje) if align_stop else max(t_max_eje, t_stop_max if (norm_stop or usa_tstop_axis) else 0.0)
            else:
                t_fin_metricas = max(1.0, float(t_sim_default), t_stop_max if (norm_stop or usa_tstop_axis) else 0.0)
            defs_p = c_inhal['defaults_evento']
            t_max_sim = max(float(t_fin_metricas), float(np.max(t_stop_eff)) + (240.0 if necesita_decay else 10.0))
            if guardar_t and len(t_vals) > 0:
                t_max_sim = max(t_max_sim, float(np.max(t_vals)) + (float(np.max(t_stop_eff)) if align_stop else 0.0))
            t_max_sim = min(1440.0, max(5.0, t_max_sim))
            dt_p = 0.2 if t_max_sim <= 180.0 else 0.5
            n_pts_p = int(round(t_max_sim / dt_p)) + 1
            t_p_grid = np.linspace(0.0, t_max_sim, n_pts_p)

            max_cp = np.zeros(nt_shape, dtype=float)
            max_ce = np.zeros(nt_shape, dtype=float)
            max_in = np.zeros(nt_shape, dtype=float)
            t_max_cp = np.zeros(nt_shape, dtype=float)
            t_max_ce = np.zeros(nt_shape, dtype=float)
            max_dce_dt = np.zeros(nt_shape, dtype=float)
            t_umbral = np.zeros(nt_shape, dtype=float)
            ce_final = np.zeros(nt_shape, dtype=float)
            ce_at_stop = np.zeros(nt_shape, dtype=float)
            cp_at_stop = np.zeros(nt_shape, dtype=float)
            t_fall50 = np.full(nt_shape, np.nan, dtype=float)
            t_fall80 = np.full(nt_shape, np.nan, dtype=float)
            t_fall_umb = np.full(nt_shape, np.nan, dtype=float)

            cp_t_all = np.zeros((len(t_vals),) + nt_shape, dtype=float) if guardar_t else None
            ce_t_all = np.zeros((len(t_vals),) + nt_shape, dtype=float) if guardar_t else None
            in_t_all = np.zeros((len(t_vals),) + nt_shape, dtype=float) if guardar_t else None

            it_p = np.nditer(peso_g, flags=['multi_index'])
            while not it_p.finished:
                idx = it_p.multi_index
                f_m = float(fac_g[idx]) if fac_g is not None else 1.0
                t_st_i = float(t_stop_eff[idx])
                tramos_i = []
                for s in ev_dicts_use:
                    ini_s, fin_s = float(s['ini']), float(s['fin'])
                    if usa_tstop_axis or t_stop_item is not None:
                        if ini_s >= t_st_i:
                            continue
                        fin_s = min(fin_s, t_st_i)
                    if ini_s < fin_s:
                        dial_s = max(0.0, min(c_inhal['dial_max_pct'], float(s['dosis']) * f_m))
                        fgf_s = max(0.2, float(s.get('fgf', defs_p['fgf'])))
                        fr_s  = max(4.0, float(s.get('fr',  defs_p['fr'])))
                        tv_s  = max(50.0, float(s.get('tv', defs_p['tv'])))
                        tramos_i.append((ini_s, fin_s, dial_s, fgf_s, fr_s, tv_s))

                in_a, et_a, ce_a, _, _, _ = simular_sevoflurano_pbpk_1f(
                    t_p_grid, tramos_i, float(peso_g[idx]), float(alt_g[idx]), sexo, float(edad_g[idx]),
                    farmaco=farmaco
                )
                if not es_sevo_ke0_pbpk:
                    k_eff_p = float(ke0_raw[idx]) if necesita_pk_params else resolver_ke0_sevo(ke0_str)
                    if np.isfinite(k_eff_p) and k_eff_p > 0.0:
                        ce_filt = np.zeros_like(et_a)
                        dec_p = float(np.exp(-k_eff_p * dt_p))
                        om_p = 1.0 - dec_p
                        for _j in range(1, len(et_a)):
                            ce_filt[_j] = ce_filt[_j - 1] * dec_p + 0.5 * (et_a[_j - 1] + et_a[_j]) * om_p
                        ce_a = np.maximum(0.0, ce_filt)
                    else:
                        ce_a = et_a.copy()
                m_met = t_p_grid <= (t_fin_metricas + 1e-9)
                if np.any(m_met):
                    et_m, ce_m, in_m, t_m = et_a[m_met], ce_a[m_met], in_a[m_met], t_p_grid[m_met]
                    i_cp = int(np.argmax(et_m)); i_ce = int(np.argmax(ce_m))
                    max_cp[idx] = float(et_m[i_cp]); t_max_cp[idx] = float(t_m[i_cp])
                    max_ce[idx] = float(ce_m[i_ce]); t_max_ce[idx] = float(t_m[i_ce])
                    max_in[idx] = float(np.max(in_m))
                    dce_m = np.gradient(ce_m, t_m) if len(t_m) >= 2 else np.zeros_like(ce_m)
                    max_dce_dt[idx] = float(dce_m[int(np.argmax(np.abs(dce_m)))])
                    t_umbral[idx] = float(np.sum(ce_m >= umbral_val) * dt_p)
                    ce_final[idx] = float(ce_m[-1])

                ce_st_i = float(np.interp(t_st_i, t_p_grid, ce_a))
                cp_st_i = float(np.interp(t_st_i, t_p_grid, et_a))
                ce_at_stop[idx] = ce_st_i; cp_at_stop[idx] = cp_st_i

                if necesita_decay and ce_st_i > 1e-9:
                    m_post = t_p_grid >= (t_st_i - 1e-9)
                    t_post, ce_post = t_p_grid[m_post], ce_a[m_post]
                    for tgt_v, arr_out in ((0.50 * ce_st_i, t_fall50), (0.20 * ce_st_i, t_fall80), (umbral_val, t_fall_umb)):
                        if np.any(ce_post >= tgt_v):
                            below = np.where(ce_post < tgt_v)[0]
                            if len(below) > 0:
                                arr_out[idx] = max(0.0, float(t_post[int(below[0])] - t_st_i))
                        elif tgt_v == umbral_val:
                            arr_out[idx] = 0.0

                if guardar_t:
                    t_q_arr = (t_vals + t_st_i) if align_stop else t_vals
                    cp_t_all[(slice(None),) + idx] = np.interp(t_q_arr, t_p_grid, et_a, left=0.0, right=float(et_a[-1]))
                    ce_t_all[(slice(None),) + idx] = np.interp(t_q_arr, t_p_grid, ce_a, left=0.0, right=float(ce_a[-1]))
                    in_t_all[(slice(None),) + idx] = np.interp(t_q_arr, t_p_grid, in_a, left=0.0, right=float(in_a[-1]))
                it_p.iternext()

            out['Histéresis (min)']           = _expandir_estatico(np.abs(t_max_ce - t_max_cp))
            out['Tiempo hasta pico Ce (min)'] = _expandir_estatico(t_max_ce)
            ce_fin_exp = _expandir_estatico(ce_final)
            t_umb_exp  = _expandir_estatico(t_umbral)
            out['Caída 50% Ce post-STOP (min)']     = _expandir_estatico(t_fall50)
            out['Caída 80% Ce post-STOP (min)']     = _expandir_estatico(t_fall80)
            out['Caída < Umbral Ce post-STOP (min)'] = _expandir_estatico(t_fall_umb)
            for _sg in ('SEV', 'ISO', 'DES'):
                out[f'Histéresis et{_sg}–Ce{_sg} (min)']         = out['Histéresis (min)']
                out[f'Tiempo hasta pico Ce{_sg} (min)']        = out['Tiempo hasta pico Ce (min)']
                out[f'Caída 50% Ce{_sg} post-STOP (min)']      = out['Caída 50% Ce post-STOP (min)']
                out[f'Caída 80% Ce{_sg} post-STOP (min)']      = out['Caída 80% Ce post-STOP (min)']
                out[f'Caída < Umbral Ce{_sg} post-STOP (min)'] = out['Caída < Umbral Ce post-STOP (min)']

            if guardar_t:
                def _acomodar_t_p(arr_t):
                    if sin_no_tiempo: return arr_t[:, 0]
                    return np.moveaxis(arr_t, 0, time_pos)
                ce_eval    = _acomodar_t_p(ce_t_all)
                cp_eval    = _acomodar_t_p(cp_t_all)
                insev_eval = _acomodar_t_p(in_t_all)
                diff_eval  = cp_eval - ce_eval
                dce_eval   = _acomodar_t_p(np.gradient(ce_t_all, t_vals, axis=0) if len(t_vals) >= 2 else np.zeros_like(ce_t_all))
            else:
                ce_eval    = max_ce
                cp_eval    = max_cp
                insev_eval = max_in
                diff_eval  = max_cp - max_ce
                dce_eval   = max_dce_dt

            if norm_stop:
                ce_ref_exp = _expandir_estatico(ce_at_stop)
                cp_ref_exp = _expandir_estatico(cp_at_stop)
                with np.errstate(all='ignore'):
                    ce_disp = np.where(ce_ref_exp > 1e-9, (ce_eval / ce_ref_exp) * 100.0, np.nan)
                    cp_disp = np.where(cp_ref_exp > 1e-9, (cp_eval / cp_ref_exp) * 100.0, np.nan)
            else:
                ce_disp, cp_disp = ce_eval, cp_eval

            _guardar_conc_out(
                out, ce_disp, cp_disp, diff_eval, dce_eval,
                ce_fin_exp, key_umbral, t_umb_exp, ce_eval / c50_val
            )
        else:
            k10 = np.where(valid_dyn, k10_raw, 0.0)
            k12 = np.where(valid_dyn, k12_raw, 0.0)
            k21 = np.where(valid_dyn, k21_raw, 0.0)
            k13 = np.where(valid_dyn, k13_raw, 0.0)
            k31 = np.where(valid_dyn, k31_raw, 0.0)
            ke0 = np.where(valid_dyn, ke0_raw, 0.0)
            V1  = np.where(valid_dyn, V1_raw, 1.0)

            guardar_t = (time_pos is not None)
            t_stop_max = float(np.max(t_stop_eff)) if necesita_stop_ref else 0.0

            if guardar_t:
                t_max_eje = max(0.5, float(np.max(t_vals)))
                if align_stop:
                    t_fin_metricas = t_stop_max + t_max_eje
                else:
                    t_fin_metricas = max(t_max_eje, t_stop_max if (norm_stop or usa_tstop_axis) else 0.0)
            else:
                t_fin_metricas = max(1.0, float(t_sim_default), t_stop_max if (norm_stop or usa_tstop_axis) else 0.0)

            t_fin_ode = max(t_fin_metricas, t_stop_max + 720.0) if necesita_decay else t_fin_metricas

            extra_cuts = [t_fin_metricas]
            if necesita_stop_ref:
                extra_cuts.extend(np.unique(t_stop_eff).tolist())
            t_wash_start = (max(t_fin_metricas, t_stop_max) + 2.0) if necesita_decay else None

            max_rate = float(max(np.max(ke0[valid_dyn]), 1.0)) if es_sevo else float(max(np.max((k10 + k12 + k13 + k21 + k31)[valid_dyn]), np.max(ke0[valid_dyn]), 1.0))
            tramos = _construir_malla_temporal(
                eventos, t_fin_ode, max_rate, extra_cuts=extra_cuts, t_wash_start=t_wash_start
            )

            x1 = np.zeros(nt_shape); x2 = np.zeros(nt_shape); x3 = np.zeros(nt_shape); ce = np.zeros(nt_shape)
            max_cp = np.zeros(nt_shape); t_max_cp = np.zeros(nt_shape)
            max_ce = np.zeros(nt_shape); t_max_ce = np.zeros(nt_shape)
            max_dce_dt = np.zeros(nt_shape); t_umbral = np.zeros(nt_shape)
            ce_final = np.zeros(nt_shape)
            k_out = k10 + k12 + k13

            stop_capt = (t_stop_eff <= 1e-9) if necesita_stop_ref else np.ones(nt_shape, dtype=bool)
            ce_at_stop = np.zeros(nt_shape, dtype=float)
            cp_at_stop = np.zeros(nt_shape, dtype=float)
            t_fall50 = np.full(nt_shape, np.nan, dtype=float)
            t_fall80 = np.full(nt_shape, np.nan, dtype=float)
            t_fall_umb = np.full(nt_shape, np.nan, dtype=float)
            ever_above_umb = np.zeros(nt_shape, dtype=bool)
            umb_arr = np.full(nt_shape, umbral_val, dtype=float)

            def _deriv(s1, s2, s3, sce, u):
                d1 = u - k_out * s1 + k21 * s2 + k31 * s3
                d2 = k12 * s1 - k21 * s2
                d3 = k13 * s1 - k31 * s3
                de = ke0 * (((s1 / V1) * escala_conc) - sce)
                return d1, d2, d3, de

            if guardar_t:
                t_h, cp_h, ce_h = [0.0], [np.zeros(nt_shape)], [np.zeros(nt_shape)]
                pasos_met = max(1, sum(n for a, b, n in tramos if b <= t_fin_metricas + 1e-9))
                stride = max(1, pasos_met // max(240, len(t_vals) * 4))
                step_global = 0

            for a, b, n_seg in tramos:
                dt = (b - a) / float(n_seg)
                t_mid_tramo = 0.5 * (a + b)
                u_seg = np.zeros(nt_shape)
                for ini, fin, tasa in eventos:
                    if ini <= t_mid_tramo < fin:
                        if es_sevo:
                            u_seg = np.asarray(tasa, dtype=float).copy()
                        else:
                            u_seg += tasa
                if usa_tstop_axis:
                    u_seg = np.where(t_mid_tramo < t_stop_eff, u_seg, 0.0)
                u_seg = np.where(valid_dyn, u_seg, 0.0)

                if es_sevo:
                    decay_sevo = np.exp(-ke0 * dt)
                    one_minus_sevo = 1.0 - decay_sevo

                for k_seg in range(n_seg):
                    t_prev = a + k_seg * dt
                    t_next = a + (k_seg + 1) * dt
                    ce_prev = ce

                    if es_sevo:
                        cp = u_seg
                        ce = np.where(ke0 > 0.0, np.maximum(0.0, ce * decay_sevo + cp * one_minus_sevo), cp)
                        dce_now = np.where(ke0 > 0.0, ke0 * (cp - ce), 0.0)
                    else:
                        a1, a2, a3, ae = _deriv(x1, x2, x3, ce, u_seg)
                        b1, b2, b3, be = _deriv(x1 + 0.5 * dt * a1, x2 + 0.5 * dt * a2, x3 + 0.5 * dt * a3, ce + 0.5 * dt * ae, u_seg)
                        c1, c2, c3, cek = _deriv(x1 + 0.5 * dt * b1, x2 + 0.5 * dt * b2, x3 + 0.5 * dt * b3, ce + 0.5 * dt * be, u_seg)
                        d1, d2, d3, de = _deriv(x1 + dt * c1, x2 + dt * c2, x3 + dt * c3, ce + dt * cek, u_seg)

                        x1 = np.maximum(0.0, x1 + (dt / 6.0) * (a1 + 2 * b1 + 2 * c1 + d1))
                        x2 = np.maximum(0.0, x2 + (dt / 6.0) * (a2 + 2 * b2 + 2 * c2 + d2))
                        x3 = np.maximum(0.0, x3 + (dt / 6.0) * (a3 + 2 * b3 + 2 * c3 + d3))
                        ce = np.maximum(0.0, ce + (dt / 6.0) * (ae + 2 * be + 2 * cek + de))

                        cp = (x1 / V1) * escala_conc
                        dce_now = ke0 * (cp - ce)

                    if t_next <= t_fin_metricas + 1e-9:
                        m_cp = cp > max_cp; max_cp[m_cp] = cp[m_cp]; t_max_cp[m_cp] = t_next
                        m_ce = ce > max_ce; max_ce[m_ce] = ce[m_ce]; t_max_ce[m_ce] = t_next
                        m_de = np.abs(dce_now) > np.abs(max_dce_dt); max_dce_dt[m_de] = dce_now[m_de]
                        t_umbral += (ce >= umbral_val) * dt
                        ce_final = ce

                        if guardar_t:
                            step_global += 1
                            if (step_global % stride == 0) or (k_seg == n_seg - 1):
                                t_h.append(t_next); cp_h.append(cp.copy()); ce_h.append(ce.copy())

                    if necesita_stop_ref:
                        if necesita_decay:
                            post_m = valid_dyn & stop_capt & (t_prev >= t_stop_eff - 1e-9)
                            if np.any(post_m):
                                ever_above_umb[post_m] |= (ce[post_m] >= umbral_val)
                                for tgt_a, cr_a in (
                                    (0.50 * ce_at_stop, t_fall50),
                                    (0.20 * ce_at_stop, t_fall80),
                                    (umb_arr, t_fall_umb)
                                ):
                                    m_cr = post_m & (ce_prev >= tgt_a) & (ce < tgt_a)
                                    if np.any(m_cr):
                                        frac = (ce_prev[m_cr] - tgt_a[m_cr]) / np.maximum(1e-12, ce_prev[m_cr] - ce[m_cr])
                                        cr_a[m_cr] = (t_prev + frac * dt) - t_stop_eff[m_cr]

                        m_cap = (~stop_capt) & (t_next >= t_stop_eff - 1e-9)
                        if np.any(m_cap):
                            ce_at_stop[m_cap] = ce[m_cap]
                            cp_at_stop[m_cap] = cp[m_cap]
                            stop_capt[m_cap] = True
                            if necesita_decay:
                                ever_above_umb[m_cap] |= (ce[m_cap] >= umbral_val)

            valid_dyn = valid_dyn & np.isfinite(max_cp) & np.isfinite(max_ce) & (max_cp < 1e12) & (max_ce < 1e12)

            out['Histéresis (min)']              = _expandir_estatico(np.where(valid_dyn, np.abs(t_max_ce - t_max_cp), np.nan))
            out['Tiempo hasta pico Ce (min)']    = _expandir_estatico(np.where(valid_dyn, t_max_ce, np.nan))
            for _sg in ('SEV', 'ISO', 'DES'):
                out[f'Histéresis et{_sg}–Ce{_sg} (min)']  = out['Histéresis (min)']
                out[f'Tiempo hasta pico Ce{_sg} (min)'] = out['Tiempo hasta pico Ce (min)']
            ce_fin_exp = _expandir_estatico(np.where(valid_dyn, ce_final, np.nan))
            t_umb_exp  = _expandir_estatico(np.where(valid_dyn, t_umbral, np.nan))

            if necesita_decay:
                f50_clean = np.where(valid_dyn & (ce_at_stop > 1e-9) & (ce < 0.50 * ce_at_stop), t_fall50, np.nan)
                f80_clean = np.where(valid_dyn & (ce_at_stop > 1e-9) & (ce < 0.20 * ce_at_stop), t_fall80, np.nan)
                fumb_clean = np.where(
                    ~valid_dyn, np.nan,
                    np.where(~ever_above_umb, 0.0, np.where(ce < umbral_val, t_fall_umb, np.nan))
                )
                out['Caída 50% Ce post-STOP (min)']         = _expandir_estatico(f50_clean)
                out['Caída 80% Ce post-STOP (min)']         = _expandir_estatico(f80_clean)
                out['Caída < Umbral Ce post-STOP (min)']    = _expandir_estatico(fumb_clean)
                for _sg in ('SEV', 'ISO', 'DES'):
                    out[f'Caída 50% Ce{_sg} post-STOP (min)']      = out['Caída 50% Ce post-STOP (min)']
                    out[f'Caída 80% Ce{_sg} post-STOP (min)']      = out['Caída 80% Ce post-STOP (min)']
                    out[f'Caída < Umbral Ce{_sg} post-STOP (min)'] = out['Caída < Umbral Ce post-STOP (min)']
            else:
                for k_dec in SALIDAS_DECAIMIENTO:
                    out[k_dec] = _expandir_estatico(np.full(nt_shape, np.nan, dtype=float))

            if guardar_t:
                t_h_arr = np.array(t_h)
                ce_h_arr = np.array(ce_h)
                off_arg = t_stop_eff if align_stop else None
                cp_t = _interpolar_tiempo(t_h_arr, np.array(cp_h), t_vals, t_offset=off_arg)
                ce_t = _interpolar_tiempo(t_h_arr, ce_h_arr, t_vals, t_offset=off_arg)
                dce_t = np.gradient(ce_t, t_vals, axis=0) if len(t_vals) >= 2 else np.zeros_like(ce_t)

                def _acomodar_t(arr_t):
                    if sin_no_tiempo: return arr_t[:, 0]
                    return np.moveaxis(arr_t, 0, time_pos)

                valid_exp = _expandir_estatico(valid_dyn)
                ce_eval   = np.where(valid_exp, _acomodar_t(ce_t), np.nan)
                cp_eval   = np.where(valid_exp, _acomodar_t(cp_t), np.nan)
                diff_eval = np.where(valid_exp, _acomodar_t(cp_t - ce_t), np.nan)
                dce_eval  = np.where(valid_exp, _acomodar_t(dce_t), np.nan)

                if necesita_bis_delay:
                    delay_nt = FarmacoMatematica.eleveld_2018_bis_delay_min(np.clip(edad_g, -100.0, 300.0))
                    off_delay = (t_stop_eff - delay_nt) if align_stop else (-delay_nt)
                    ce_t_delay = _interpolar_tiempo(t_h_arr, ce_h_arr, t_vals, t_offset=off_delay, left_val=0.0)
                    ce_eval_delay = np.where(valid_exp, _acomodar_t(ce_t_delay), np.nan)
            else:
                ce_eval   = np.where(valid_dyn, max_ce, np.nan)
                cp_eval   = np.where(valid_dyn, max_cp, np.nan)
                diff_eval = np.where(valid_dyn, max_cp - max_ce, np.nan)
                dce_eval  = np.where(valid_dyn, max_dce_dt, np.nan)

            if norm_stop:
                ce_ref_exp = _expandir_estatico(ce_at_stop)
                cp_ref_exp = _expandir_estatico(cp_at_stop)
                with np.errstate(all='ignore'):
                    ce_disp = np.where(ce_ref_exp > 1e-9, (ce_eval / ce_ref_exp) * 100.0, np.nan)
                    cp_disp = np.where(cp_ref_exp > 1e-9, (cp_eval / cp_ref_exp) * 100.0, np.nan)
            else:
                ce_disp, cp_disp = ce_eval, cp_eval

            _guardar_conc_out(
                out, ce_disp, cp_disp, diff_eval, dce_eval,
                ce_fin_exp, key_umbral, t_umb_exp, ce_eval / c50_val
            )

    edad_eval = _expandir_estatico(edad_g)
    mask_inval_eval = (~_expandir_estatico(valid_dyn)) if (valid_dyn is not None) else None
    if es_sevo:
        mac_40_f = float(c_inhal['mac_40'])
        mac_ref_nd = mac_40_f * (10.0 ** (-0.00269 * (np.maximum(1.0, edad_eval) - 40.0)))
        out['MAC (Mapleson 1996)'] = np.where(mask_inval_eval, np.nan, cp_eval / np.maximum(0.05, mac_ref_nd)) if mask_inval_eval is not None else (cp_eval / np.maximum(0.05, mac_ref_nd))
        in_val_nd = insev_eval if insev_eval is not None else cp_eval
        out[f'in{sg_inhal} (%)'] = in_val_nd
        out['inSEV (%)'] = in_val_nd

    for s_req in salidas_req:
        if s_req == SALIDA_PD_MARCADA:
            ce_pd_in = ce_eval_delay if (pd_item in ('BIS con delay (Eleveld 2018)', 'BIS con delay (Eleveld 2018 / Edad)') and ce_eval_delay is not None) else ce_eval
            val_pd = _evaluar_pd_vectorizado(pd_item, farmaco, ce_pd_in, cp_eval, edad_eval) if pd_item else np.full_like(ce_eval, np.nan)
            if mask_inval_eval is not None:
                val_pd = np.where(mask_inval_eval, np.nan, val_pd)
            out[s_req] = val_pd
        elif s_req.startswith('PD: '):
            ce_pd_in = ce_eval_delay if (s_req in ('PD: BIS con delay (Eleveld 2018)', 'PD: BIS con delay (Eleveld 2018 / Edad)') and ce_eval_delay is not None) else ce_eval
            val_pd = _evaluar_pd_vectorizado(s_req, farmaco, ce_pd_in, cp_eval, edad_eval)
            if mask_inval_eval is not None:
                val_pd = np.where(mask_inval_eval, np.nan, val_pd)
            out[s_req] = val_pd

    salidas_iso_req = {s for s in salidas_req if s.startswith('Iso: ')}
    if salidas_iso_req:
        if iso_item and iso_item != 'Ninguno':
            co_eval = _expandir_estatico(co_lib)
            # Opción A: Sevoflurano evalúa isobologramas con etSEV% (cp_eval); fármacos IV con Ce (ce_eval)
            conc_iso_eval = cp_eval if es_sevo else ce_eval
            iso_res = evaluar_isobola_nd(iso_item, farmaco, conc_iso_eval, edad_eval, co_eval, salidas_iso_req, eeg_sel=eeg_sel)
            if mask_inval_eval is not None:
                for k_iso, v_iso in list(iso_res.items()):
                    if k_iso != '_unit' and isinstance(v_iso, np.ndarray):
                        iso_res[k_iso] = np.where(mask_inval_eval, np.nan, v_iso)
            out.update(iso_res)
        else:
            out['_unit'] = ''
            for s in salidas_iso_req:
                out[s] = np.full_like(ce_eval, np.nan)

    return out
