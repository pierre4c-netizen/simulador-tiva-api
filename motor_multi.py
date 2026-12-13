# =====================================================================
# motor_multi.py — Motor Multi-Fármaco (67 interacciones, pEEG + NSRI y 3D)
# =====================================================================
import numpy as np
from scipy.integrate import odeint
from typing import Dict, Any, List, Tuple, Optional
from catalogos import (
    INHAL_PBPK_CONSTANTES,
    SEVO_PBPK_CONSTANTES,
    calcular_mac_inhalatorio_mapleson,
    calcular_mac_sevo_mapleson,
    es_inhalatorio,
    sigla_inhalatorio,
    ordenar_az_antiguedad,
)
from farmaco_math import FarmacoMatematica, get_pk_params, clean_arr
from sevo_pbpk import resolver_ke0_sevo, simular_sevoflurano_1f, simular_sevoflurano_pbpk_1f

MULTI_FARMACOS_META = {
    'Propofol': {
        'tipo_admin': 'iv',
        'unidad': 'ug/ml',
        'color_cp': '#d32f2f',
        'color_ce': '#1565c0',
        'lim_default': 10.0,
        'pk_default': 'Eleveld 2018 Arterial - Con Opioides (Propósito General)',
        'ke0_default': 'Eleveld 2018 Arterial'
    },
    'Remifentanilo': {
        'tipo_admin': 'iv',
        'unidad': 'ng/ml',
        'color_cp': '#e65100',
        'color_ce': '#2e7d32',
        'lim_default': 12.0,
        'pk_default': 'Minto 1997 (Masa corporal magra y Edad)',
        'ke0_default': 'Minto 1997'
    },
    'Fentanilo': {
        'tipo_admin': 'iv',
        'unidad': 'ng/ml',
        'color_cp': '#ad1457',
        'color_ce': '#6a1b9a',
        'lim_default': 8.0,
        'pk_default': 'Shafer 1990 (Peso Corporal Total)',
        'ke0_default': 'Ke0 0.147 (Scott 1987)'
    },
    'Ketamina': {
        'tipo_admin': 'iv',
        'unidad': 'ng/ml',
        'color_cp': '#00695c',
        'color_ce': '#00838f',
        'lim_default': 1000.0,
        'pk_default': 'Kamp 2020 (Alométrico)',
        'ke0_default': 'Ke0 0.238 (Navarrete 2025)'
    },
    'Sevoflurano': {
        'tipo_admin': 'inhalatorio',
        'unidad': '%',
        'color_cp': '#f9a825',
        'color_ce': '#ef6c00',
        'lim_default': 5.0,
        'pk_default': 'Equilibrio inmediato (CeSEV% = etSEV%)',
        'ke0_default': 'Equilibrio inmediato (CeSEV% = etSEV%)'
    },
    'Isoflurano': {
        'tipo_admin': 'inhalatorio',
        'unidad': '%',
        'color_cp': '#8e24aa',
        'color_ce': '#4a148c',
        'lim_default': 3.5,
        'pk_default': 'Equilibrio inmediato (CeISO% = etISO%)',
        'ke0_default': 'Equilibrio inmediato (CeISO% = etISO%)'
    },
    'Desflurano': {
        'tipo_admin': 'inhalatorio',
        'unidad': '%',
        'color_cp': '#0288d1',
        'color_ce': '#01579b',
        'lim_default': 12.0,
        'pk_default': 'Equilibrio inmediato (CeDES% = etDES%)',
        'ke0_default': 'Equilibrio inmediato (CeDES% = etDES%)'
    }
}

MULTI_FARMACOS_IV = ['Propofol', 'Remifentanilo', 'Fentanilo', 'Ketamina']
MULTI_FARMACOS_ALL = ['Propofol', 'Remifentanilo', 'Fentanilo', 'Ketamina', 'Sevoflurano', 'Isoflurano', 'Desflurano']

_ALIAS_INTERACCION_MULTI = {
    'Propofol + Fentanilo — LOC (Smith 1994 / Edad)': 'Propofol + Fentanilo — LOC (Smith 1994)',
}


# Catálogo unificado de 67 interacciones (4 triples + 63 pares IV y Balanceada)
# Convención: eje_x = hipnótico/principal en el Radar 2D, eje_y = co-agente, fondo = 3er fármaco (eje Z en isoplanos 3D)
MULTI_INTERACCIONES = {
    # --- INTERACCIONES TRIPLES (3 FÁRMACOS -> ISOPLANOS 3D X, Y, Z) ---
    'Triple: Propofol + Remifentanilo + Fentanilo — BIS (Jeleazcov 2008)': {
        'farmacos': ('Propofol', 'Remifentanilo', 'Fentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Remifentanilo', 'fondo': 'Fentanilo',
        'tipo': 'bis', 'z_lbl': 'BIS', 'z_lim': (0.0, 100.0),
        'iso_hi': 40.0, 'iso_lo': 60.0, 'lbl_hi': 'BIS 40', 'lbl_lo': 'BIS 60',
        'xlim': 10.0, 'ylim': 15.0, 'flim': 8.0, 'cmap': 'viridis', 'invert': True
    },
    'Triple: Propofol + Fentanilo + Sevoflurano — Tolerancia LMA ΔANI < 20% (Wang 2026)': {
        'farmacos': ('Propofol', 'Fentanilo', 'Sevoflurano'),
        'eje_x': 'Propofol', 'eje_y': 'Fentanilo', 'fondo': 'Sevoflurano',
        'tipo': 'prob', 'z_lbl': 'Prob. Tol. LMA ΔANI < 20% (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isoplano 95%', 'lbl_lo': 'Isoplano 50%',
        'xlim': 8.0, 'ylim': 3.5, 'flim': 3.5, 'cmap': 'plasma', 'invert': False
    },
    'Triple: Propofol + Remifentanilo + Sevoflurano — PTOL (Hannivoort 2016)': {
        'farmacos': ('Propofol', 'Remifentanilo', 'Sevoflurano'),
        'eje_x': 'Propofol', 'eje_y': 'Remifentanilo', 'fondo': 'Sevoflurano',
        'tipo': 'prob', 'z_lbl': 'PTOL (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isoplano 95%', 'lbl_lo': 'Isoplano 50%',
        'xlim': 10.0, 'ylim': 12.0, 'flim': 4.0, 'cmap': 'plasma', 'invert': False
    },
    'Triple: Propofol + Remifentanilo + Sevoflurano — NSRI (Hannivoort 2016)': {
        'farmacos': ('Propofol', 'Remifentanilo', 'Sevoflurano'),
        'eje_x': 'Propofol', 'eje_y': 'Remifentanilo', 'fondo': 'Sevoflurano',
        'tipo': 'nsri', 'z_lbl': 'NSRI (0–100)', 'z_lim': (0.0, 100.0),
        'iso_hi': 13.5, 'iso_lo': 50.0, 'lbl_hi': 'NSRI 13.5 (95%)', 'lbl_lo': 'NSRI 50 (50%)',
        'xlim': 10.0, 'ylim': 12.0, 'flim': 4.0, 'cmap': 'viridis', 'invert': True
    },

    # --- PROPOFOL + REMIFENTANILO (12) ---
    'Propofol + Remifentanilo — BIS (Bouillon 2004)': {
        'farmacos': ('Propofol', 'Remifentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'bis', 'z_lbl': 'BIS', 'z_lim': (0.0, 100.0),
        'iso_hi': 40.0, 'iso_lo': 60.0, 'lbl_hi': 'BIS 40', 'lbl_lo': 'BIS 60',
        'xlim': 10.0, 'ylim': 15.0, 'cmap': 'viridis', 'invert': True
    },
    'Propofol + Remifentanilo — LOC (Bouillon 2004)': {
        'farmacos': ('Propofol', 'Remifentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. LOC (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 10.0, 'ylim': 15.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Remifentanilo — Tolerancia Laringoscopia (Bouillon 2004)': {
        'farmacos': ('Propofol', 'Remifentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. Tol. Laringoscopia (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 12.0, 'ylim': 15.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Remifentanilo — MOAA/S ≤ 1 (Johnson 2008)': {
        'farmacos': ('Propofol', 'Remifentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. MOAA/S ≤ 1 (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 10.0, 'ylim': 15.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Remifentanilo — MOAA/S ≥ 2 (Johnson 2008)': {
        'farmacos': ('Propofol', 'Remifentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. MOAA/S ≥ 2 (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 10.0, 'ylim': 15.0, 'cmap': 'plasma', 'invert': True
    },
    'Propofol + Remifentanilo — MOAA/S ≤ 3 (Kern 2004)': {
        'farmacos': ('Propofol', 'Remifentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. MOAA/S ≤ 3 (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 10.0, 'ylim': 15.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Remifentanilo — MOAA/S ≥ 4 (Kern 2004)': {
        'farmacos': ('Propofol', 'Remifentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. MOAA/S ≥ 4 (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 10.0, 'ylim': 15.0, 'cmap': 'plasma', 'invert': True
    },
    'Propofol + Remifentanilo — Tolerancia Laringoscopia (Kern 2004)': {
        'farmacos': ('Propofol', 'Remifentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. Tol. Laringoscopia (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 12.0, 'ylim': 15.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Remifentanilo — Tolerancia Estímulo Mecánico (Kern 2004)': {
        'farmacos': ('Propofol', 'Remifentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. Tol. Mecánica (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 10.0, 'ylim': 15.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Remifentanilo — Tolerancia Estímulo Eléctrico (Kern 2004)': {
        'farmacos': ('Propofol', 'Remifentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. Tol. Eléctrica (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 10.0, 'ylim': 15.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Remifentanilo — PSI-2 (Kuizenga 2019)': {
        'farmacos': ('Propofol', 'Remifentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'psi', 'z_lbl': 'PSI-2', 'z_lim': (0.0, 100.0),
        'iso_hi': 25.0, 'iso_lo': 50.0, 'lbl_hi': 'PSI 25', 'lbl_lo': 'PSI 50',
        'xlim': 10.0, 'ylim': 15.0, 'cmap': 'viridis', 'invert': True
    },
    'Propofol + Remifentanilo — BIS (Jeleazcov 2008)': {
        'farmacos': ('Propofol', 'Remifentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'bis', 'z_lbl': 'BIS', 'z_lim': (0.0, 100.0),
        'iso_hi': 40.0, 'iso_lo': 60.0, 'lbl_hi': 'BIS 40', 'lbl_lo': 'BIS 60',
        'xlim': 10.0, 'ylim': 15.0, 'cmap': 'viridis', 'invert': True
    },

    # --- PROPOFOL + FENTANILO (13) + REMIFENTANILO + FENTANILO (1) ---
    'Propofol + Fentanilo — LOC (Smith 1994)': {
        'farmacos': ('Propofol', 'Fentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. LOC (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 10.0, 'ylim': 8.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Fentanilo — No Movimiento (Smith 1994)': {
        'farmacos': ('Propofol', 'Fentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. No Movimiento (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 18.0, 'ylim': 8.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Fentanilo — No Movimiento (Kazama 1998)': {
        'farmacos': ('Propofol', 'Fentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. No Movimiento (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 15.0, 'ylim': 8.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Fentanilo — No ↑ PAS 15% (Kazama 1998)': {
        'farmacos': ('Propofol', 'Fentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. No ↑ PAS 15% (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 15.0, 'ylim': 8.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Fentanilo — ↓ PAS 15% (Kazama 1998)': {
        'farmacos': ('Propofol', 'Fentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. ↓ PAS 15% (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 10.0, 'ylim': 8.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Fentanilo — ↓ PAS 30% (Kazama 1998)': {
        'farmacos': ('Propofol', 'Fentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. ↓ PAS 30% (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 10.0, 'ylim': 8.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Fentanilo — ↓ PAS 40% (Kazama 1998)': {
        'farmacos': ('Propofol', 'Fentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. ↓ PAS 40% (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 10.0, 'ylim': 8.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Fentanilo — ↓ FC 15% (Kazama 1998)': {
        'farmacos': ('Propofol', 'Fentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. ↓ FC 15% (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 10.0, 'ylim': 8.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Fentanilo — ↓ FC 30% (Kazama 1998)': {
        'farmacos': ('Propofol', 'Fentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. ↓ FC 30% (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 10.0, 'ylim': 8.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Fentanilo — Tolerancia LMA ΔANI < 20% (Wang 2026)': {
        'farmacos': ('Propofol', 'Fentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. Tol. LMA ΔANI < 20% (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 15.0, 'ylim': 5.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Fentanilo — BIS (Jeleazcov 2008)': {
        'farmacos': ('Propofol', 'Fentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'bis', 'z_lbl': 'BIS', 'z_lim': (0.0, 100.0),
        'iso_hi': 40.0, 'iso_lo': 60.0, 'lbl_hi': 'BIS 40', 'lbl_lo': 'BIS 60',
        'xlim': 10.0, 'ylim': 8.0, 'cmap': 'viridis', 'invert': True
    },
    'Remifentanilo + Fentanilo — BIS (Jeleazcov 2008)': {
        'farmacos': ('Remifentanilo', 'Fentanilo'),
        'eje_x': 'Remifentanilo', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'bis', 'z_lbl': 'BIS', 'z_lim': (0.0, 100.0),
        'iso_hi': 40.0, 'iso_lo': 60.0, 'lbl_hi': 'BIS 40', 'lbl_lo': 'BIS 60',
        'xlim': 35.0, 'ylim': 15.0, 'cmap': 'viridis', 'invert': True
    },
    'Propofol + Fentanilo — BIS (Wiczling 2016)': {
        'farmacos': ('Propofol', 'Fentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'bis', 'z_lbl': 'BIS', 'z_lim': (0.0, 100.0),
        'iso_hi': 40.0, 'iso_lo': 60.0, 'lbl_hi': 'BIS 40', 'lbl_lo': 'BIS 60',
        'xlim': 10.0, 'ylim': 8.0, 'cmap': 'viridis', 'invert': True
    },
    'Propofol + Fentanilo — BIS (Bienert 2020)': {
        'farmacos': ('Propofol', 'Fentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'bis', 'z_lbl': 'BIS', 'z_lim': (0.0, 100.0),
        'iso_hi': 40.0, 'iso_lo': 60.0, 'lbl_hi': 'BIS 40', 'lbl_lo': 'BIS 60',
        'xlim': 10.0, 'ylim': 8.0, 'cmap': 'viridis', 'invert': True
    },

    # --- PROPOFOL + KETAMINA (5) ---
    'Propofol + Ketamina — Tolerancia Nocicepción Visceral (Shen 2026)': {
        'farmacos': ('Propofol', 'Ketamina'),
        'eje_x': 'Propofol', 'eje_y': 'Ketamina', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. No Movimiento (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 10.0, 'ylim': 1000.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Ketamina — LOC (Hui 1995)': {
        'farmacos': ('Propofol', 'Ketamina'),
        'eje_x': 'Propofol', 'eje_y': 'Ketamina', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. LOC (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 10.0, 'ylim': 1000.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Ketamina — Tolerancia Estímulo Eléctrico (Hui 1995)': {
        'farmacos': ('Propofol', 'Ketamina'),
        'eje_x': 'Propofol', 'eje_y': 'Ketamina', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. Tol. Eléctrica (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 12.0, 'ylim': 1000.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Ketamina — CHWSS ≤ 2 (Coulter 2014)': {
        'farmacos': ('Propofol', 'Ketamina'),
        'eje_x': 'Propofol', 'eje_y': 'Ketamina', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. Sedación CHWSS ≤ 2 (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 10.0, 'ylim': 1000.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Ketamina — Tolerancia Estímulo Eléctrico (Coulter 2014)': {
        'farmacos': ('Propofol', 'Ketamina'),
        'eje_x': 'Propofol', 'eje_y': 'Ketamina', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. Tol. Eléctrica (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 12.0, 'ylim': 1000.0, 'cmap': 'plasma', 'invert': False
    },

    # --- REMIFENTANILO + KETAMINA (1) ---
    'Remifentanilo + Ketamina — Conservación Ventilación Minuto (Jonkman 2018)': {
        'farmacos': ('Remifentanilo', 'Ketamina'),
        'eje_x': 'Ketamina', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'vent', 'z_lbl': 'Ventilación Preservada (%)', 'z_lim': (0.0, 105.0),
        'iso_hi': 50.0, 'iso_lo': 80.0, 'lbl_hi': 'Vent. 50%', 'lbl_lo': 'Vent. 80%',
        'xlim': 1000.0, 'ylim': 10.0, 'cmap': 'plasma', 'invert': True
    },

    # --- PROPOFOL + SEVOFLURANO (1) ---
    'Propofol + Sevoflurano — Tolerancia LMA ΔANI < 20% (Wang 2026)': {
        'farmacos': ('Propofol', 'Sevoflurano'),
        'eje_x': 'Propofol', 'eje_y': 'Sevoflurano', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. Tol. LMA ΔANI < 20% (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 15.0, 'ylim': 8.0, 'cmap': 'plasma', 'invert': False
    },

    # --- SEVOFLURANO + FENTANILO (7) ---
    'Sevoflurano + Fentanilo — LOC (Katoh 1998)': {
        'farmacos': ('Sevoflurano', 'Fentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. LOC (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 5.0, 'ylim': 8.0, 'cmap': 'plasma', 'invert': False
    },
    'Sevoflurano + Fentanilo — No Movimiento (Katoh 1998)': {
        'farmacos': ('Sevoflurano', 'Fentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. No Movimiento (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 5.0, 'ylim': 8.0, 'cmap': 'plasma', 'invert': False
    },
    'Sevoflurano + Fentanilo — No Movimiento (Katoh 1999)': {
        'farmacos': ('Sevoflurano', 'Fentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. No Movimiento (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 5.0, 'ylim': 8.0, 'cmap': 'plasma', 'invert': False
    },
    'Sevoflurano + Fentanilo — No ↑ FC 15% / ↑ MAP 15% (Katoh 1999)': {
        'farmacos': ('Sevoflurano', 'Fentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. No ↑ FC/MAP 15% (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 6.0, 'ylim': 8.0, 'cmap': 'plasma', 'invert': False
    },
    'Sevoflurano + Fentanilo — No Movimiento (Vereecke 2013)': {
        'farmacos': ('Sevoflurano', 'Fentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. No Movimiento (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 5.0, 'ylim': 8.0, 'cmap': 'plasma', 'invert': False
    },
    'Sevoflurano + Fentanilo — No ↑ FC 15% / ↑ PAS 15% (Vereecke 2013)': {
        'farmacos': ('Sevoflurano', 'Fentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. No ↑ FC/PAS 15% (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 6.0, 'ylim': 8.0, 'cmap': 'plasma', 'invert': False
    },
    'Sevoflurano + Fentanilo — Tolerancia LMA ΔANI < 20% (Wang 2026)': {
        'farmacos': ('Sevoflurano', 'Fentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Fentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. Tol. LMA ΔANI < 20% (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 6.0, 'ylim': 5.0, 'cmap': 'plasma', 'invert': False
    },

    # --- SEVOFLURANO + REMIFENTANILO (17) ---
    'Sevoflurano + Remifentanilo — BIS (Manyam 2007)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'bis', 'z_lbl': 'BIS', 'z_lim': (0.0, 100.0),
        'iso_hi': 40.0, 'iso_lo': 60.0, 'lbl_hi': 'BIS 40', 'lbl_lo': 'BIS 60',
        'xlim': 6.0, 'ylim': 15.0, 'cmap': 'viridis', 'invert': True
    },
    'Sevoflurano + Remifentanilo — BIS pre-Laringoscopia (Heyse 2014)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'bis', 'z_lbl': 'BIS', 'z_lim': (0.0, 100.0),
        'iso_hi': 40.0, 'iso_lo': 60.0, 'lbl_hi': 'BIS 40', 'lbl_lo': 'BIS 60',
        'xlim': 6.0, 'ylim': 15.0, 'cmap': 'viridis', 'invert': True
    },
    'Sevoflurano + Remifentanilo — BIS post-Laringoscopia (Heyse 2014)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'bis', 'z_lbl': 'BIS', 'z_lim': (0.0, 100.0),
        'iso_hi': 40.0, 'iso_lo': 60.0, 'lbl_hi': 'BIS 40', 'lbl_lo': 'BIS 60',
        'xlim': 6.0, 'ylim': 15.0, 'cmap': 'viridis', 'invert': True
    },
    'Sevoflurano + Remifentanilo — SE pre-Laringoscopia (Heyse 2014)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'bis', 'z_lbl': 'State Entropy (SE)', 'z_lim': (0.0, 100.0),
        'iso_hi': 40.0, 'iso_lo': 60.0, 'lbl_hi': 'SE 40', 'lbl_lo': 'SE 60',
        'xlim': 6.0, 'ylim': 15.0, 'cmap': 'viridis', 'invert': True
    },
    'Sevoflurano + Remifentanilo — SE post-Laringoscopia (Heyse 2014)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'bis', 'z_lbl': 'State Entropy (SE)', 'z_lim': (0.0, 100.0),
        'iso_hi': 40.0, 'iso_lo': 60.0, 'lbl_hi': 'SE 40', 'lbl_lo': 'SE 60',
        'xlim': 6.0, 'ylim': 15.0, 'cmap': 'viridis', 'invert': True
    },
    'Sevoflurano + Remifentanilo — RE pre-Laringoscopia (Heyse 2014)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'bis', 'z_lbl': 'Response Entropy (RE)', 'z_lim': (0.0, 100.0),
        'iso_hi': 40.0, 'iso_lo': 60.0, 'lbl_hi': 'RE 40', 'lbl_lo': 'RE 60',
        'xlim': 6.0, 'ylim': 15.0, 'cmap': 'viridis', 'invert': True
    },
    'Sevoflurano + Remifentanilo — RE post-Laringoscopia (Heyse 2014)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'bis', 'z_lbl': 'Response Entropy (RE)', 'z_lim': (0.0, 100.0),
        'iso_hi': 40.0, 'iso_lo': 60.0, 'lbl_hi': 'RE 40', 'lbl_lo': 'RE 60',
        'xlim': 6.0, 'ylim': 15.0, 'cmap': 'viridis', 'invert': True
    },
    'Sevoflurano + Remifentanilo — PSI-2 (Kuizenga 2019)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'psi', 'z_lbl': 'PSI-2', 'z_lim': (0.0, 100.0),
        'iso_hi': 25.0, 'iso_lo': 50.0, 'lbl_hi': 'PSI 25', 'lbl_lo': 'PSI 50',
        'xlim': 6.0, 'ylim': 15.0, 'cmap': 'viridis', 'invert': True
    },
    'Sevoflurano + Remifentanilo — MOAA/S ≤ 1 (Manyam 2006)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. MOAA/S ≤ 1 (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 5.0, 'ylim': 15.0, 'cmap': 'plasma', 'invert': False
    },
    'Sevoflurano + Remifentanilo — MOAA/S ≥ 4 (Manyam 2006)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. MOAA/S ≥ 4 (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 5.0, 'ylim': 15.0, 'cmap': 'plasma', 'invert': False
    },
    'Sevoflurano + Remifentanilo — Tolerancia Laringoscopia (Manyam 2006)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. Tol. Laringoscopia (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 5.0, 'ylim': 15.0, 'cmap': 'plasma', 'invert': False
    },
    'Sevoflurano + Remifentanilo — Tolerancia Estímulo Mecánico (Manyam 2006)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. Tol. Mecánica (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 5.0, 'ylim': 15.0, 'cmap': 'plasma', 'invert': False
    },
    'Sevoflurano + Remifentanilo — Tolerancia Estímulo Eléctrico (Manyam 2006)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. Tol. Eléctrica (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 5.0, 'ylim': 15.0, 'cmap': 'plasma', 'invert': False
    },
    'Sevoflurano + Remifentanilo — Tolerancia Estímulo Térmico (Manyam 2006)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. Tol. Térmica (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 5.0, 'ylim': 15.0, 'cmap': 'plasma', 'invert': False
    },
    'Sevoflurano + Remifentanilo — MOAA/S ≤ 1 (Johnson 2010)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. MOAA/S ≤ 1 (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 4.0, 'ylim': 15.0, 'cmap': 'plasma', 'invert': False
    },
    'Sevoflurano + Remifentanilo — MOAA/S ≥ 2 (Johnson 2010)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. MOAA/S ≥ 2 (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 4.0, 'ylim': 15.0, 'cmap': 'plasma', 'invert': True
    },
    'Sevoflurano + Remifentanilo — Tolerancia Estímulo Mecánico (Johnson 2010)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'Prob. Tol. Mecánica (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 4.0, 'ylim': 15.0, 'cmap': 'plasma', 'invert': False
    },

    # --- HANNIVOORT 2016 PARES (6) ---
    'Propofol + Remifentanilo — PTOL (Hannivoort 2016)': {
        'farmacos': ('Propofol', 'Remifentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'PTOL (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 12.0, 'ylim': 12.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Remifentanilo — NSRI (Hannivoort 2016)': {
        'farmacos': ('Propofol', 'Remifentanilo'),
        'eje_x': 'Propofol', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'nsri', 'z_lbl': 'NSRI (0–100)', 'z_lim': (0.0, 100.0),
        'iso_hi': 13.5, 'iso_lo': 50.0, 'lbl_hi': 'NSRI 13.5 (95%)', 'lbl_lo': 'NSRI 50 (50%)',
        'xlim': 12.0, 'ylim': 12.0, 'cmap': 'viridis', 'invert': True
    },
    'Sevoflurano + Remifentanilo — PTOL (Hannivoort 2016)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'PTOL (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 5.0, 'ylim': 12.0, 'cmap': 'plasma', 'invert': False
    },
    'Sevoflurano + Remifentanilo — NSRI (Hannivoort 2016)': {
        'farmacos': ('Sevoflurano', 'Remifentanilo'),
        'eje_x': 'Sevoflurano', 'eje_y': 'Remifentanilo', 'fondo': None,
        'tipo': 'nsri', 'z_lbl': 'NSRI (0–100)', 'z_lim': (0.0, 100.0),
        'iso_hi': 13.5, 'iso_lo': 50.0, 'lbl_hi': 'NSRI 13.5 (95%)', 'lbl_lo': 'NSRI 50 (50%)',
        'xlim': 5.0, 'ylim': 12.0, 'cmap': 'viridis', 'invert': True
    },
    'Propofol + Sevoflurano — PTOL (Hannivoort 2016)': {
        'farmacos': ('Propofol', 'Sevoflurano'),
        'eje_x': 'Propofol', 'eje_y': 'Sevoflurano', 'fondo': None,
        'tipo': 'prob', 'z_lbl': 'PTOL (%)', 'z_lim': (0.0, 100.0),
        'iso_hi': 95.0, 'iso_lo': 50.0, 'lbl_hi': 'Isóbola 95%', 'lbl_lo': 'Isóbola 50%',
        'xlim': 14.0, 'ylim': 5.0, 'cmap': 'plasma', 'invert': False
    },
    'Propofol + Sevoflurano — NSRI (Hannivoort 2016)': {
        'farmacos': ('Propofol', 'Sevoflurano'),
        'eje_x': 'Propofol', 'eje_y': 'Sevoflurano', 'fondo': None,
        'tipo': 'nsri', 'z_lbl': 'NSRI (0–100)', 'z_lim': (0.0, 100.0),
        'iso_hi': 13.5, 'iso_lo': 50.0, 'lbl_hi': 'NSRI 13.5 (95%)', 'lbl_lo': 'NSRI 50 (50%)',
        'xlim': 14.0, 'ylim': 5.0, 'cmap': 'viridis', 'invert': True
    }
}

_MANYAM_2006_PARAMS = {
    'MOAA/S ≤ 1': (7.30, 7.84, 0.23, 3.94),
    'MOAA/S ≥ 4': (4.19, 4.25, 0.28, 0.58),
    'Mecánico': (3.82, 2.43, 0.54, 1.27),
    'Térmico': (3.38, 1.32, 0.55, 3.47),
    'Eléctrico': (3.27, 0.97, 0.088, 1.09),
    'Laringoscopia': (3.70, 2.36, 0.54, 1.22),
}


def _clean_2d(mat: np.ndarray) -> List[List[Optional[float]]]:
    """Convierte una matriz 2D de numpy a listas JSON-seguras (NaN/Inf -> None)."""
    return [
        [float(v) if np.isfinite(v) else None for v in row]
        for row in np.asarray(mat, dtype=float)
    ]


def _etiqueta_eje_multi(farmaco: str) -> str:
    if es_inhalatorio(farmaco):
        return f'et{sigla_inhalatorio(farmaco)} (%)'
    u = MULTI_FARMACOS_META.get(farmaco, {}).get('unidad', '')
    return f"{farmaco} Ce ({u})" if u else f"{farmaco} Ce"


def _heyse_2014_params(nombre_inter: str):
    if 'BIS' in nombre_inter:
        return 89.5, 1.88, 27.3, (2.29 if 'post' in nombre_inter else 1.99)
    if 'SE ' in nombre_inter:
        return 97.1, 1.87, 16.2, (2.13 if 'post' in nombre_inter else 1.82)
    return 103.0, 2.08, 18.2, (2.24 if 'post' in nombre_inter else 1.88)


def _greco_params_multi(nombre_inter: str):
    if 'Johnson 2010' in nombre_inter:
        if 'Mecánico' in nombre_inter or 'Mecanico' in nombre_inter:
            return 0.89, 1.2, 0.8, 3.1, False
        return 0.78, 50.2, 12.4, 4.4, ('≥ 2' in nombre_inter)
    if 'Manyam 2007' in nombre_inter:
        return 2.37, 38.02, 0.52, 1.12, True
    if 'Johnson 2008' in nombre_inter:
        if '≥ 2' in nombre_inter:
            return 1.3, 10.5, 2.8, 3.5, True
        return 2.2, 33.1, 3.6, 5.0, False
    # Kern 2004 (Propofol + Remifentanilo)
    if 'Laringoscopia' in nombre_inter:
        return 5.60, 48.9, 33.2, 2.2, False
    if 'Mecánico' in nombre_inter or 'Mecanico' in nombre_inter:
        return 4.16, 8.84, 8.2, 8.3, False
    if 'Eléctrico' in nombre_inter or 'Electrico' in nombre_inter:
        return 4.56, 21.3, 14.7, 6.0, False
    return 1.8, 12.5, 5.1, 5.8, ('≥ 4' in nombre_inter)


def _jonkman_remi_iso_ket_vec(ce_remi_arr: np.ndarray, target_prob: float) -> np.ndarray:
    """Inversión analítica exacta y vectorizada para Jonkman 2018 (Ce Ketamina en función de Ce Remifentanilo)."""
    c_r = np.maximum(0.0, np.asarray(ce_remi_arr, dtype=float))
    res = np.full_like(c_r, np.nan, dtype=float)
    y1 = 1.0 / (1.0 + (c_r / 1.24) ** 8.44)
    y2_0 = 1.0 / (1.0 + (c_r / 0.46) ** 4.37)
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


def _wang_prop_sevo_iso_cprop(c_sevo: np.ndarray, target_prob: float) -> np.ndarray:
    """Resuelve Ce Propofol requerido dado etSEV (%) para Propofol + Sevoflurano (Wang 2026)."""
    FM = FarmacoMatematica
    s_arr = np.asarray(c_sevo, dtype=float)
    s_max = max(8.0, float(np.nanmax(s_arr)) if len(s_arr) else 8.0)
    s_eval = np.linspace(0.0, s_max, 70)
    p_eval = np.array([float(FM.wang_2026_triple_iso_cprop(0.0, float(sv), target_prob)) for sv in s_eval], dtype=float)
    return np.interp(s_arr, s_eval, p_eval, left=np.nan, right=np.nan)


def _etiqueta_limpia_interaccion_multi(clave: str, n_farmacos: int) -> str:
    """Genera etiqueta visible 'Doble: <Efecto>' o 'Triple: <Efecto>' sin repetir nombres de fármacos."""
    efecto = clave.split('— ', 1)[1].strip() if '— ' in clave else clave.strip()
    pref = 'Triple' if n_farmacos >= 3 else 'Doble'
    return f"{pref}: {efecto}"


def interacciones_disponibles_multi(activos: list) -> list:
    """Coincidencia exacta: 2 fármacos -> solo Dobles; 3 fármacos -> solo Triples; 4+ -> ninguno."""
    s_act = set(activos)
    if len(s_act) not in (2, 3):
        return []
    return [
        nombre for nombre, meta in MULTI_INTERACCIONES.items()
        if set(meta['farmacos']) == s_act
    ]


def interacciones_compatibles_multi(activos: list) -> list:
    """Devuelve pares (etiqueta_limpia, clave_interna) ordenados A -> Z y luego antiguo -> nuevo."""
    claves = interacciones_disponibles_multi(activos)
    pares = [
        (_etiqueta_limpia_interaccion_multi(k, len(MULTI_INTERACCIONES[k]['farmacos'])), k)
        for k in claves
    ]
    pares = ordenar_az_antiguedad(pares)
    return [('Ninguno', 'Ninguno')] + pares


def evaluar_interaccion_multi(nombre_inter: str, cx, cy, edad: float, cz_fondo=0.0):
    """Evalúa el efecto combinado Z(cx, cy[, cz_fondo]) para cualquier modelo de MULTI_INTERACCIONES."""
    FM = FarmacoMatematica
    x = np.clip(np.asarray(cx, dtype=float), 0.0, None)
    y = np.clip(np.asarray(cy, dtype=float), 0.0, None)
    zf = np.clip(np.asarray(cz_fondo, dtype=float), 0.0, None)

    if nombre_inter == 'Triple: Propofol + Remifentanilo + Fentanilo — BIS (Jeleazcov 2008)':
        return FM.jeleazcov_2008_bis(x, y, zf)

    if nombre_inter == 'Triple: Propofol + Fentanilo + Sevoflurano — Tolerancia LMA ΔANI < 20% (Wang 2026)':
        return FM.wang_2026_triple_prob(x, y, zf, as_percent=True)

    if nombre_inter == 'Propofol + Sevoflurano — Tolerancia LMA ΔANI < 20% (Wang 2026)':
        return FM.wang_2026_triple_prob(x, 0.0, y, as_percent=True)

    if 'Hannivoort 2016' in nombre_inter:
        is_nsri = ('NSRI' in nombre_inter)
        if nombre_inter.startswith('Triple:'):
            cs_v, cp_v, cr_v = zf, x, y
        elif 'Propofol + Remifentanilo' in nombre_inter:
            cs_v, cp_v, cr_v = 0.0, x, y
        elif 'Sevoflurano + Remifentanilo' in nombre_inter:
            cs_v, cp_v, cr_v = x, 0.0, y
        else:  # Propofol + Sevoflurano
            cs_v, cp_v, cr_v = y, x, 0.0
        return FM.hannivoort_2016_nsri(cs_v, cp_v, cr_v) if is_nsri else FM.hannivoort_2016_ptol(cs_v, cp_v, cr_v, as_percent=True)

    if 'Bouillon 2004' in nombre_inter:
        if 'BIS' in nombre_inter:
            return FM.bouillon_2004_bis(x, y)
        ef = 'LOC' if 'LOC' in nombre_inter else 'Laringoscopia'
        return FM.bouillon_2004_prob(x, y, efecto=ef, as_percent=True)

    if any(k in nombre_inter for k in ('Johnson 2008', 'Johnson 2010', 'Kern 2004', 'Manyam 2007')):
        ec_s, ec_r, alp, n, inv = _greco_params_multi(nombre_inter)
        return FM.greco_prob(x, y, ec_s, ec_r, alp, n, invert=inv, as_percent=True)

    if 'Manyam 2006' in nombre_inter:
        for k, (b0, b1, b2, b3) in _MANYAM_2006_PARAMS.items():
            if k in nombre_inter:
                return FM.manyam_prob(x, y, b0, b1, b2, b3, as_percent=True)

    if 'Heyse 2014' in nombre_inter:
        e0, gamma, c50_r, c50_s = _heyse_2014_params(nombre_inter)
        return FM.heyse_2014_prob(x, y, e0, c50_s, c50_r, gamma)

    if 'Kuizenga 2019' in nombre_inter:
        f_hyp = 'Sevoflurano' if 'Sevoflurano' in nombre_inter else 'Propofol'
        return FM.kuizenga_2019_prob(x, f_hyp, 'PSI', y)

    if 'Katoh' in nombre_inter:
        if 'LOC' in nombre_inter:
            ef = 'LOC 1998'
        elif 'No Movimiento (Katoh 1998)' in nombre_inter:
            ef = 'Somática 1998'
        elif 'No Movimiento (Katoh 1999)' in nombre_inter:
            ef = 'Somática 1999'
        else:
            ef = 'Simpática 1999'
        return FM.katoh_prob(x, y, ef, as_percent=True)

    if 'Vereecke 2013' in nombre_inter:
        is_mov = 'Movimiento' in nombre_inter
        c50_f = 2.07 if is_mov else 0.43
        c50_s = 1.73 if is_mov else 4.60
        return FM.vereecke_prob(x, y, c50_s, c50_f, 0.931, 6.40, as_percent=True)

    if 'Jeleazcov 2008' in nombre_inter:
        if 'Propofol' not in nombre_inter:
            return FM.jeleazcov_2008_bis(0.0, x, y)
        if 'Remifentanilo' in nombre_inter:
            return FM.jeleazcov_2008_bis(x, y, 0.0)
        return FM.jeleazcov_2008_bis(x, 0.0, y)

    if 'Smith 1994' in nombre_inter:
        ef = 'LOC' if 'LOC' in nombre_inter else 'No Movimiento'
        return FM.smith_1994_prop_principal_prob(y, x, edad, efecto=ef, as_percent=True)

    if 'Kazama 1998' in nombre_inter:
        ef_map = {
            '↓ FC 15%': 'Disminución FC 15%', '↓ FC 30%': 'Disminución FC 30%',
            '↓ PAS 15%': 'Disminución PAS 15%', '↓ PAS 30%': 'Disminución PAS 30%',
            '↓ PAS 40%': 'Disminución PAS 40%', 'No Movimiento': 'Respuesta Somática',
            'No ↑ PAS 15%': 'Supresión Aumento PAS 15%'
        }
        ef = next((v for k, v in ef_map.items() if k in nombre_inter), 'Respuesta Somática')
        return FM.kazama_1998_prob(x, y, ef, as_percent=True)

    if 'Wang 2026' in nombre_inter:
        c50_m = 4.29 if 'Sevoflurano' in nombre_inter else 9.77
        return FM.wang_2026_prob(x, y, c50_m, as_percent=True)

    if 'Wiczling 2016' in nombre_inter:
        return FM.wiczling_2016_bis(x, y)

    if 'Bienert 2020' in nombre_inter:
        return FM.bienert_2020_bis(x, y)

    if 'Shen 2026' in nombre_inter:
        return FM.shen_2026_prob(x, y, as_percent=True)

    if 'Hui 1995' in nombre_inter:
        ef = 'Tolerancia al Estímulo Eléctrico' if 'Eléctrico' in nombre_inter else 'LOC'
        return FM.hui_1995_prob(x, y, efecto=ef, as_percent=True)

    if 'Coulter 2014' in nombre_inter:
        ef = 'Eléctrico' if 'Eléctrico' in nombre_inter else 'CHWSS'
        return FM.coulter_2014_prob(x, y, efecto=ef, as_percent=True)

    if 'Jonkman 2018' in nombre_inter:
        return FM.jonkman_remi_principal_prob(x, y, as_percent=True)

    return np.full_like(x, np.nan, dtype=float)


def calcular_isobolas_multi(nombre_inter: str, y_vec: np.ndarray, edad: float, cz_fondo: float = 0.0):
    """Devuelve (x_iso_hi, x_iso_lo) en función de y_vec para el Radar 2D."""
    FM = FarmacoMatematica
    yv = np.asarray(y_vec, dtype=float)
    x_hi = np.full_like(yv, np.nan, dtype=float)
    x_lo = np.full_like(yv, np.nan, dtype=float)

    if nombre_inter == 'Triple: Propofol + Remifentanilo + Fentanilo — BIS (Jeleazcov 2008)':
        cf_val = max(0.0, float(cz_fondo))
        def _iso_tri(tgt):
            e_r = (94.0 - tgt) / (tgt - 9.8)
            c_req = e_r ** (1.0 / 1.27)
            cp = 4.8 * (c_req - (yv / 19.6) - (cf_val / 7.8))
            cp[cp < 0.0] = np.nan
            return cp
        return _iso_tri(40.0), _iso_tri(60.0)

    if nombre_inter == 'Triple: Propofol + Fentanilo + Sevoflurano — Tolerancia LMA ΔANI < 20% (Wang 2026)':
        cs_val = max(0.0, float(cz_fondo))
        y_eval = np.linspace(0.0, max(3.5, float(np.nanmax(yv)) if len(yv) else 3.5), 55)
        p95 = np.array([float(FM.wang_2026_triple_iso_cprop(float(vf), cs_val, 0.95)) for vf in y_eval], dtype=float)
        p50 = np.array([float(FM.wang_2026_triple_iso_cprop(float(vf), cs_val, 0.50)) for vf in y_eval], dtype=float)
        return (
            np.interp(yv, y_eval, p95, left=np.nan, right=np.nan),
            np.interp(yv, y_eval, p50, left=np.nan, right=np.nan)
        )

    if nombre_inter == 'Propofol + Sevoflurano — Tolerancia LMA ΔANI < 20% (Wang 2026)':
        return _wang_prop_sevo_iso_cprop(yv, 0.95), _wang_prop_sevo_iso_cprop(yv, 0.50)

    if 'Hannivoort 2016' in nombre_inter:
        if nombre_inter.startswith('Triple:'):
            cs_val = max(0.0, float(cz_fondo))
            return FM.hannivoort_2016_iso_cprop(cs_val, yv, 0.95), FM.hannivoort_2016_iso_cprop(cs_val, yv, 0.50)
        if 'Propofol + Remifentanilo' in nombre_inter:
            return FM.hannivoort_2016_iso_cprop(0.0, yv, 0.95), FM.hannivoort_2016_iso_cprop(0.0, yv, 0.50)
        if 'Sevoflurano + Remifentanilo' in nombre_inter:
            return FM.hannivoort_2016_iso_csevo(0.0, yv, 0.95), FM.hannivoort_2016_iso_csevo(0.0, yv, 0.50)
        # Propofol + Sevoflurano (eje_x=Propofol, eje_y=Sevoflurano)
        return FM.hannivoort_2016_iso_cprop(yv, 0.0, 0.95), FM.hannivoort_2016_iso_cprop(yv, 0.0, 0.50)

    if 'Bouillon 2004' in nombre_inter:
        if 'BIS' in nombre_inter:
            return FM.bouillon_2004_bis_iso_cprop(yv, 40.0), FM.bouillon_2004_bis_iso_cprop(yv, 60.0)
        ef = 'LOC' if 'LOC' in nombre_inter else 'Laringoscopia'
        return FM.bouillon_2004_iso_cprop(yv, 0.95, ef), FM.bouillon_2004_iso_cprop(yv, 0.50, ef)

    if any(k in nombre_inter for k in ('Johnson 2008', 'Johnson 2010', 'Kern 2004', 'Manyam 2007')):
        ec_s, ec_r, alp, n, inv = _greco_params_multi(nombre_inter)
        if 'Manyam 2007' in nombre_inter:
            return (
                FM.greco_iso_cs(yv, ec_s, ec_r, alp, n, 0.40, invert=True),
                FM.greco_iso_cs(yv, ec_s, ec_r, alp, n, 0.60, invert=True)
            )
        return (
            FM.greco_iso_cs(yv, ec_s, ec_r, alp, n, 0.95, invert=inv),
            FM.greco_iso_cs(yv, ec_s, ec_r, alp, n, 0.50, invert=inv)
        )

    if 'Manyam 2006' in nombre_inter:
        for k, (b0, b1, b2, b3) in _MANYAM_2006_PARAMS.items():
            if k in nombre_inter:
                return (
                    FM.manyam_iso_cs(yv, b0, b1, b2, b3, 0.95),
                    FM.manyam_iso_cs(yv, b0, b1, b2, b3, 0.50)
                )

    if 'Heyse 2014' in nombre_inter:
        e0, gamma, c50_r, c50_s = _heyse_2014_params(nombre_inter)
        return (
            FM.heyse_2014_iso_csevo(yv, 40.0, e0, c50_s, c50_r, gamma),
            FM.heyse_2014_iso_csevo(yv, 60.0, e0, c50_s, c50_r, gamma)
        )

    if 'Kuizenga 2019' in nombre_inter:
        f_hyp = 'Sevoflurano' if 'Sevoflurano' in nombre_inter else 'Propofol'
        return (
            FM.kuizenga_2019_iso_c(f_hyp, 'PSI', yv, 25.0),
            FM.kuizenga_2019_iso_c(f_hyp, 'PSI', yv, 50.0)
        )

    if 'Katoh' in nombre_inter:
        if 'LOC' in nombre_inter:
            ef = 'LOC 1998'
        elif 'No Movimiento (Katoh 1998)' in nombre_inter:
            ef = 'Somática 1998'
        elif 'No Movimiento (Katoh 1999)' in nombre_inter:
            ef = 'Somática 1999'
        else:
            ef = 'Simpática 1999'
        return FM.katoh_iso_csevo(yv, 0.95, ef), FM.katoh_iso_csevo(yv, 0.50, ef)

    if 'Vereecke 2013' in nombre_inter:
        is_mov = 'Movimiento' in nombre_inter
        c50_f = 2.07 if is_mov else 0.43
        c50_s = 1.73 if is_mov else 4.60
        return (
            FM.vereecke_iso_cs(yv, c50_s, c50_f, 0.931, 6.40, 0.95),
            FM.vereecke_iso_cs(yv, c50_s, c50_f, 0.931, 6.40, 0.50)
        )

    if 'Jeleazcov 2008' in nombre_inter:
        if 'Propofol' not in nombre_inter:
            return (
                FM.jeleazcov_2008_iso_opioide_opioide(yv, 40.0, 'Fentanilo'),
                FM.jeleazcov_2008_iso_opioide_opioide(yv, 60.0, 'Fentanilo')
            )
        opio = 'Remifentanilo' if 'Remifentanilo' in nombre_inter else 'Fentanilo'
        return (
            FM.jeleazcov_2008_iso_cprop(yv, 40.0, opio),
            FM.jeleazcov_2008_iso_cprop(yv, 60.0, opio)
        )

    if 'Smith 1994' in nombre_inter:
        if 'LOC' in nombre_inter:
            b50 = max(1.0, 4.9 - 0.09 * (edad - 20.0))
            b95 = b50 * (5.4 / 3.3)
            fr = (0.50 * yv) / (0.75 + yv)
        else:
            b50, b95 = 15.2, 27.4
            fr = (0.95 * (yv ** 1.4)) / (0.63 ** 1.4 + yv ** 1.4)
        return b95 * (1.0 - fr), b50 * (1.0 - fr)

    if 'Kazama 1998' in nombre_inter:
        ef_map = {
            '↓ FC 15%': 'Disminución FC 15%', '↓ FC 30%': 'Disminución FC 30%',
            '↓ PAS 15%': 'Disminución PAS 15%', '↓ PAS 30%': 'Disminución PAS 30%',
            '↓ PAS 40%': 'Disminución PAS 40%', 'No Movimiento': 'Respuesta Somática',
            'No ↑ PAS 15%': 'Supresión Aumento PAS 15%'
        }
        ef = next((v for k, v in ef_map.items() if k in nombre_inter), 'Respuesta Somática')
        return FM.kazama_1998_iso_cprop(yv, 0.95, ef), FM.kazama_1998_iso_cprop(yv, 0.50, ef)

    if 'Wang 2026' in nombre_inter:
        c50_m = 4.29 if 'Sevoflurano' in nombre_inter else 9.77
        y_eval = np.linspace(0.0, max(5.0, float(np.nanmax(yv)) if len(yv) else 5.0), 60)
        x95_e = FM.wang_2026_iso_cm(y_eval, c50_m, 0.95)
        x50_e = FM.wang_2026_iso_cm(y_eval, c50_m, 0.50)
        return (
            np.interp(yv, y_eval, x95_e, left=np.nan, right=np.nan),
            np.interp(yv, y_eval, x50_e, left=np.nan, right=np.nan)
        )

    if 'Wiczling 2016' in nombre_inter:
        return FM.wiczling_2016_iso_cprop(yv, 40.0), FM.wiczling_2016_iso_cprop(yv, 60.0)

    if 'Bienert 2020' in nombre_inter:
        return FM.bienert_2020_iso_cprop(yv, 40.0), FM.bienert_2020_iso_cprop(yv, 60.0)

    if 'Shen 2026' in nombre_inter:
        return FM.shen_2026_iso_cx(yv, 0.95, 'prop'), FM.shen_2026_iso_cx(yv, 0.50, 'prop')

    if 'Hui 1995' in nombre_inter:
        ef = 'Tolerancia al Estímulo Eléctrico' if 'Eléctrico' in nombre_inter else 'LOC'
        return FM.hui_1995_iso_cx(yv, 0.95, ef, 'prop'), FM.hui_1995_iso_cx(yv, 0.50, ef, 'prop')

    if 'Coulter 2014' in nombre_inter:
        ef = 'Eléctrico' if 'Eléctrico' in nombre_inter else 'CHWSS'
        return FM.coulter_2014_iso_cx(yv, 0.95, ef, 'prop'), FM.coulter_2014_iso_cx(yv, 0.50, ef, 'prop')

    if 'Jonkman 2018' in nombre_inter:
        return _jonkman_remi_iso_ket_vec(yv, 0.50), _jonkman_remi_iso_ket_vec(yv, 0.80)

    return x_hi, x_lo


def calcular_isoplanos_3d_triple(nombre_inter: str, X_grid: np.ndarray, Y_grid: np.ndarray, z_lim: float):
    """Calcula las dos superficies isoplanas Z_hi(X, Y) y Z_lo(X, Y) donde el eje Z es el 3er fármaco."""
    FM = FarmacoMatematica
    z_hi = np.full_like(X_grid, np.nan, dtype=float)
    z_lo = np.full_like(X_grid, np.nan, dtype=float)

    if nombre_inter == 'Triple: Propofol + Remifentanilo + Fentanilo — BIS (Jeleazcov 2008)':
        def _plane_bis(tgt):
            c_req = ((94.0 - tgt) / (tgt - 9.8)) ** (1.0 / 1.27)
            zf = 7.8 * (c_req - (X_grid / 4.8) - (Y_grid / 19.6))
            zf[(zf < 0.0) | (zf > z_lim)] = np.nan
            return zf
        return _plane_bis(40.0), _plane_bis(60.0)

    if nombre_inter == 'Triple: Propofol + Fentanilo + Sevoflurano — Tolerancia LMA ΔANI < 20% (Wang 2026)':
        z_hi = FM.wang_2026_triple_iso_csevo(X_grid, Y_grid, 0.95)
        z_lo = FM.wang_2026_triple_iso_csevo(X_grid, Y_grid, 0.50)
        z_hi[(z_hi < 0.0) | (z_hi > z_lim)] = np.nan
        z_lo[(z_lo < 0.0) | (z_lo > z_lim)] = np.nan
        return z_hi, z_lo

    if 'Hannivoort 2016' in nombre_inter and nombre_inter.startswith('Triple:'):
        z_hi = FM.hannivoort_2016_iso_csevo(X_grid, Y_grid, 0.95)
        z_lo = FM.hannivoort_2016_iso_csevo(X_grid, Y_grid, 0.50)
        z_hi[(z_hi < 0.0) | (z_hi > z_lim)] = np.nan
        z_lo[(z_lo < 0.0) | (z_lo > z_lim)] = np.nan
        return z_hi, z_lo

    return z_hi, z_lo


def _estimar_peeg_paralelo_multi(pd_dict: dict, ke0_dict: dict, meta_inter: dict):
    """Devuelve TODAS las curvas pEEG y NSRI (Hannivoort 2016) correspondientes a la pareja o triple del
    isobolograma seleccionado (sea o no de pEEG/NSRI), excluyendo combinaciones con Ketamina.
    Recibe pd_dict donde Sevoflurano ya corresponde a etSEV% (Cp) y los fármacos IV a Ce."""
    FM = FarmacoMatematica
    if not meta_inter:
        return []
    f_inter = set(meta_inter.get('farmacos', ()))
    if 'Ketamina' in f_inter:
        return []

    def _ok(f):
        return (f in pd_dict) and (ke0_dict.get(f, 0.0) > 0.0)

    curvas = []
    if f_inter == {'Propofol', 'Remifentanilo', 'Fentanilo'} and _ok('Propofol') and _ok('Remifentanilo') and _ok('Fentanilo'):
        curvas.append((
            'BIS Triple (Jeleazcov 2008)',
            FM.jeleazcov_2008_bis(pd_dict['Propofol'], pd_dict['Remifentanilo'], pd_dict['Fentanilo']),
            '#0288d1', '-.'
        ))
    elif f_inter == {'Propofol', 'Remifentanilo', 'Sevoflurano'} and _ok('Propofol') and _ok('Remifentanilo') and _ok('Sevoflurano'):
        curvas.append((
            'NSRI Triple (Hannivoort 2016)',
            FM.hannivoort_2016_nsri(pd_dict['Sevoflurano'], pd_dict['Propofol'], pd_dict['Remifentanilo']),
            '#d81b60', '-.'
        ))
    elif f_inter == {'Propofol', 'Remifentanilo'} and _ok('Propofol') and _ok('Remifentanilo'):
        curvas.append((
            'BIS (Bouillon 2004)',
            FM.bouillon_2004_bis(pd_dict['Propofol'], pd_dict['Remifentanilo']),
            '#0288d1', '-.'
        ))
        curvas.append((
            'BIS (Jeleazcov 2008)',
            FM.jeleazcov_2008_bis(pd_dict['Propofol'], pd_dict['Remifentanilo'], 0.0),
            '#00897b', '--'
        ))
        curvas.append((
            'PSI-2 (Kuizenga 2019)',
            FM.kuizenga_2019_prob(pd_dict['Propofol'], 'Propofol', 'PSI', pd_dict['Remifentanilo']),
            '#ef6c00', ':'
        ))
        curvas.append((
            'NSRI (Hannivoort 2016)',
            FM.hannivoort_2016_nsri(0.0, pd_dict['Propofol'], pd_dict['Remifentanilo']),
            '#d81b60', '-.'
        ))
    elif f_inter == {'Propofol', 'Fentanilo'} and _ok('Propofol') and _ok('Fentanilo'):
        curvas.append((
            'BIS (Jeleazcov 2008)',
            FM.jeleazcov_2008_bis(pd_dict['Propofol'], 0.0, pd_dict['Fentanilo']),
            '#0288d1', '-.'
        ))
        curvas.append((
            'BIS (Wiczling 2016)',
            FM.wiczling_2016_bis(pd_dict['Propofol'], pd_dict['Fentanilo']),
            '#00897b', '--'
        ))
        curvas.append((
            'BIS (Bienert 2020)',
            FM.bienert_2020_bis(pd_dict['Propofol'], pd_dict['Fentanilo']),
            '#ef6c00', ':'
        ))
    elif f_inter == {'Remifentanilo', 'Fentanilo'} and _ok('Remifentanilo') and _ok('Fentanilo'):
        curvas.append((
            'BIS (Jeleazcov 2008)',
            FM.jeleazcov_2008_bis(0.0, pd_dict['Remifentanilo'], pd_dict['Fentanilo']),
            '#0288d1', '-.'
        ))
    elif f_inter == {'Sevoflurano', 'Remifentanilo'} and _ok('Sevoflurano') and _ok('Remifentanilo'):
        cs = pd_dict['Sevoflurano']
        cr = pd_dict['Remifentanilo']
        curvas.append((
            'BIS (Manyam 2007)',
            FM.manyam_2007_sevo_principal_bis(cr, cs),
            '#1565c0', '-.'
        ))
        curvas.append((
            'BIS pre-Lar. (Heyse 2014)',
            FM.heyse_2014_prob(cs, cr, 89.5, 1.99, 27.3, 1.88),
            '#0288d1', '--'
        ))
        curvas.append((
            'BIS post-Lar. (Heyse 2014)',
            FM.heyse_2014_prob(cs, cr, 89.5, 2.29, 27.3, 1.88),
            '#29b6f6', ':'
        ))
        curvas.append((
            'SE pre-Lar. (Heyse 2014)',
            FM.heyse_2014_prob(cs, cr, 97.1, 1.82, 16.2, 1.87),
            '#00897b', '--'
        ))
        curvas.append((
            'SE post-Lar. (Heyse 2014)',
            FM.heyse_2014_prob(cs, cr, 97.1, 2.13, 16.2, 1.87),
            '#4db6ac', ':'
        ))
        curvas.append((
            'RE pre-Lar. (Heyse 2014)',
            FM.heyse_2014_prob(cs, cr, 103.0, 1.88, 18.2, 2.08),
            '#5e35b1', '--'
        ))
        curvas.append((
            'RE post-Lar. (Heyse 2014)',
            FM.heyse_2014_prob(cs, cr, 103.0, 2.24, 18.2, 2.08),
            '#9575cd', ':'
        ))
        curvas.append((
            'PSI-2 (Kuizenga 2019)',
            FM.kuizenga_2019_prob(cs, 'Sevoflurano', 'PSI', cr),
            '#ef6c00', '-.'
        ))
        curvas.append((
            'NSRI (Hannivoort 2016)',
            FM.hannivoort_2016_nsri(cs, 0.0, cr),
            '#d81b60', '-'
        ))
    elif f_inter == {'Propofol', 'Sevoflurano'} and _ok('Propofol') and _ok('Sevoflurano'):
        curvas.append((
            'NSRI (Hannivoort 2016)',
            FM.hannivoort_2016_nsri(pd_dict['Sevoflurano'], pd_dict['Propofol'], 0.0),
            '#d81b60', '-.'
        ))
    return curvas


def simular_multi_api(
    peso: float,
    altura: float,
    sexo: str,
    edad: float,
    farmacos_config: Dict[str, Dict[str, Any]],
    interaccion: str,
    minutos_simulacion: int = 120,
    t_eval_min: float = 15.0,
) -> Dict[str, Any]:
    """Simula 2 o más fármacos simultáneos (IV + Sevoflurano estándar/PBPK) y devuelve
    curvas PK, interacción Z(t), isóbolas 2D, superficie/isoplanos 3D y curvas pEEG + NSRI."""
    max_ev_fin = 0.0
    for cfg in farmacos_config.values():
        for e in cfg.get("eventos", []):
            max_ev_fin = max(max_ev_fin, float(e.get("fin_min", 0.0)))
    minutos_totales = max(int(minutos_simulacion), int(np.ceil(max_ev_fin)) + 60 if max_ev_fin > 0 else int(minutos_simulacion))
    t_arr = np.linspace(0.0, float(minutos_totales), (minutos_totales * 10) + 1)

    interaccion_norm = _ALIAS_INTERACCION_MULTI.get(interaccion, interaccion)
    cp_dict, ce_dict, ke0_dict = {}, {}, {}
    insev_arr, mac_arr = None, None
    pbpk_info = None
    ingas_por_farmaco: Dict[str, Any] = {}
    mac_por_farmaco: Dict[str, Any] = {}
    pbpk_info_por_farmaco: Dict[str, Any] = {}

    for f_nom, cfg in farmacos_config.items():
        if f_nom not in MULTI_FARMACOS_META:
            continue
        mod_pk = cfg.get("modelo_pk", "Ninguno")
        if mod_pk == 'Ross-Minto 2008 (Pediátrico / Peso Corporal Total y Edad)':
            mod_pk = 'Ross-Minto 2008 (Pediátrico / Híbrido)'
        ke0_str = cfg.get("ke0_tpeak", "Ninguno")
        eventos = cfg.get("eventos", [])

        if es_inhalatorio(f_nom):
            c_inh = INHAL_PBPK_CONSTANTES.get(f_nom, SEVO_PBPK_CONSTANTES)
            dial_max = float(c_inh["dial_max_pct"])
            mac_edad = calcular_mac_inhalatorio_mapleson(edad, f_nom)
            if "PBPK" in str(mod_pk):
                defs = c_inh["defaults_evento"]
                tramos = [
                    (
                        float(e["ini_min"]), float(e["fin_min"]),
                        max(0.0, min(dial_max, float(e.get("dial_pct") if e.get("dial_pct") is not None else e.get("tasa_ug_min", 0.0)))),
                        float(e.get("fgf_lmin") if e.get("fgf_lmin") is not None else defs["fgf"]),
                        float(e.get("fr_rpm") if e.get("fr_rpm") is not None else defs["fr"]),
                        float(e.get("vt_ml") if e.get("vt_ml") is not None else defs["tv"]),
                    )
                    for e in eventos if float(e["ini_min"]) < float(e["fin_min"])
                ]
                in_a, et_a, ce_a, mac_a, _, info_f = simular_sevoflurano_pbpk_1f(
                    t_arr, tramos, peso, altura, sexo, edad, farmaco=f_nom
                )
                cp_dict[f_nom] = et_a
                ce_dict[f_nom] = ce_a
                ke0_dict[f_nom] = 1.0
                ingas_por_farmaco[f_nom] = clean_arr(np.round(in_a, 3))
                mac_por_farmaco[f_nom] = clean_arr(np.round(mac_a, 3))
                pbpk_info_por_farmaco[f_nom] = info_f
                if f_nom == "Sevoflurano" or mac_arr is None:
                    insev_arr = in_a
                    mac_arr = mac_a
                    pbpk_info = info_f
            else:
                k_s = resolver_ke0_sevo(ke0_str)
                tramos = [
                    (
                        float(e["ini_min"]),
                        float(e["fin_min"]),
                        max(0.0, float(e.get("dial_pct") if e.get("dial_pct") is not None else e.get("tasa_ug_min", 0.0))),
                    )
                    for e in eventos if float(e["ini_min"]) < float(e["fin_min"])
                ]
                et_a, ce_a = simular_sevoflurano_1f(t_arr, tramos, k_s)
                mac_a = et_a / max(0.05, mac_edad)
                cp_dict[f_nom] = et_a
                ce_dict[f_nom] = ce_a
                ke0_dict[f_nom] = 1.0 if k_s >= 0.0 else 0.0
                mac_por_farmaco[f_nom] = clean_arr(np.round(mac_a, 3))
                if f_nom == "Sevoflurano" or mac_arr is None:
                    mac_arr = mac_a
        else:
            k10, k12, k21, k13, k31, ke0, V1, V2, V3 = get_pk_params(
                f_nom, mod_pk, ke0_str, peso, altura, sexo, edad
            )
            escala = 0.001 if f_nom == "Propofol" else 1.0
            evs = [
                (float(e["ini_min"]), float(e["fin_min"]), float(e.get("tasa_ug_min", 0.0)))
                for e in eventos if float(e["ini_min"]) < float(e["fin_min"])
            ]
            if not evs or V1 <= 0.0:
                cp_dict[f_nom] = np.zeros_like(t_arr)
                ce_dict[f_nom] = np.zeros_like(t_arr)
                ke0_dict[f_nom] = float(ke0)
                continue

            def _ode(y, t_o, _evs=evs, _k10=k10, _k12=k12, _k21=k21, _k13=k13, _k31=k31, _ke0=ke0, _V1=V1, _esc=escala):
                x1, x2, x3, ce = y
                u = sum(r for a, b, r in _evs if a <= t_o < b or (t_o == b and b == float(minutos_totales)))
                return [
                    u - (_k10 + _k12 + _k13) * x1 + _k21 * x2 + _k31 * x3,
                    _k12 * x1 - _k21 * x2,
                    _k13 * x1 - _k31 * x3,
                    _ke0 * ((x1 / _V1) * _esc - ce),
                ]

            tcrit = sorted(list({t for a, b, _ in evs for t in (a, b) if 0.0 <= t <= float(minutos_totales)}))
            sol = odeint(_ode, [0.0, 0.0, 0.0, 0.0], t_arr, tcrit=tcrit if tcrit else None)
            cp_dict[f_nom] = np.clip((sol[:, 0] / V1) * escala, 0.0, None)
            ce_dict[f_nom] = np.clip(sol[:, 3], 0.0, None)
            ke0_dict[f_nom] = float(ke0)

    # Opción A: inhalatorios usan etGAS% (cp_dict) para interacciones, radar 2D, 3D y pEEG/NSRI;
    # los fármacos IV usan Ce (ce_dict). cp_dict y ce_dict se devuelven intactos para PK.
    pd_dict = {
        k: (cp_dict[k] if es_inhalatorio(k) and k in cp_dict else v)
        for k, v in ce_dict.items()
    }

    meta = MULTI_INTERACCIONES.get(interaccion_norm)
    z_arr = np.full_like(t_arr, np.nan)
    isobolas_radar: Dict[str, Any] = {}
    superficie_3d: Dict[str, Any] = {}
    peeg_nsri: Dict[str, Any] = {}
    meta_interaccion: Dict[str, Any] = {}

    if meta is not None:
        fx, fy, ff = meta["eje_x"], meta["eje_y"], meta.get("fondo")
        meta_interaccion = {
            "eje_x": fx,
            "eje_y": fy,
            "fondo": ff,
            "tipo": meta["tipo"],
            "z_lbl": meta["z_lbl"],
            "z_lim": list(meta["z_lim"]),
            "iso_hi": meta["iso_hi"],
            "iso_lo": meta["iso_lo"],
            "lbl_hi": meta["lbl_hi"],
            "lbl_lo": meta["lbl_lo"],
            "xlim": meta["xlim"],
            "ylim": meta["ylim"],
            "flim": meta.get("flim"),
            "invert": meta["invert"],
        }

        if fx in pd_dict and fy in pd_dict and (ff is None or ff in pd_dict):
            cz_arr = pd_dict[ff] if ff is not None else 0.0
            z_arr = evaluar_interaccion_multi(interaccion_norm, pd_dict[fx], pd_dict[fy], edad=edad, cz_fondo=cz_arr)

            max_x_obs = float(np.nanmax(pd_dict[fx])) if len(pd_dict[fx]) > 0 else 0.0
            max_y_obs = float(np.nanmax(pd_dict[fy])) if len(pd_dict[fy]) > 0 else 0.0
            x_max = max(float(meta["xlim"]), max_x_obs * 1.15)
            y_max = max(float(meta["ylim"]), max_y_obs * 1.15)
            y_grid = np.linspace(0.0, y_max, 80)
            cf_pt_raw = float(np.interp(t_eval_min, t_arr, pd_dict[ff])) if ff is not None else 0.0
            cf_pt = cf_pt_raw if np.isfinite(cf_pt_raw) else 0.0
            x_hi, x_lo = calcular_isobolas_multi(interaccion_norm, y_grid, edad=edad, cz_fondo=cf_pt)

            nota_corte = ""
            if ff is not None:
                if es_inhalatorio(ff):
                    nota_corte = f"Corte en t={t_eval_min:.1f} min · et{sigla_inhalatorio(ff)} = {cf_pt:.2f} %"
                else:
                    u_f = MULTI_FARMACOS_META.get(ff, {}).get("unidad", "")
                    nota_corte = f"Corte en t={t_eval_min:.1f} min · {ff} Ce = {cf_pt:.2f} {u_f}"

            isobolas_radar = {
                "eje_x": fx,
                "eje_y": fy,
                "fondo": ff,
                "xlabel": _etiqueta_eje_multi(fx),
                "ylabel": _etiqueta_eje_multi(fy),
                "nota": nota_corte,
                "cf_fondo_en_t": round(cf_pt, 3),
                "xlim": float(x_max),
                "ylim": float(y_max),
                "y_grid": clean_arr(y_grid),
                "x_hi": clean_arr(x_hi),
                "x_lo": clean_arr(x_lo),
                "lbl_hi": meta["lbl_hi"],
                "lbl_lo": meta["lbl_lo"],
            }

            # --- SUPERFICIE 3D (PARES) O ISOPLANOS 3D (TRIPLES) ---
            if ff is None:
                res_3d = 26
                x_lin = np.linspace(0.0, x_max, res_3d)
                y_lin = np.linspace(0.0, y_max, res_3d)
                X_g, Y_g = np.meshgrid(x_lin, y_lin)
                Z_g = evaluar_interaccion_multi(interaccion_norm, X_g, Y_g, edad=edad, cz_fondo=0.0)

                x_hi_3d = np.where((x_hi >= 0.0) & (x_hi <= x_max), x_hi, np.nan)
                x_lo_3d = np.where((x_lo >= 0.0) & (x_lo <= x_max), x_lo, np.nan)

                superficie_3d = {
                    "es_triple": False,
                    "eje_x": fx,
                    "eje_y": fy,
                    "eje_z": None,
                    "xlabel": _etiqueta_eje_multi(fx),
                    "ylabel": _etiqueta_eje_multi(fy),
                    "zlabel": meta["z_lbl"],
                    "xlim": round(float(x_max), 3),
                    "ylim": round(float(y_max), 3),
                    "zlim": [float(meta["z_lim"][0]), float(meta["z_lim"][1])],
                    "cmap": meta.get("cmap", "viridis"),
                    "iso_hi": float(meta["iso_hi"]),
                    "iso_lo": float(meta["iso_lo"]),
                    "lbl_hi": meta["lbl_hi"],
                    "lbl_lo": meta["lbl_lo"],
                    "x_mesh": _clean_2d(np.round(X_g, 3)),
                    "y_mesh": _clean_2d(np.round(Y_g, 3)),
                    "z_mesh": _clean_2d(np.round(Z_g, 2)),
                    "iso_y": clean_arr(np.round(y_grid, 3)),
                    "iso_x_hi": clean_arr(np.round(x_hi_3d, 3)),
                    "iso_x_lo": clean_arr(np.round(x_lo_3d, 3)),
                }
            else:
                max_f_obs = float(np.nanmax(pd_dict[ff])) if len(pd_dict[ff]) > 0 else 0.0
                z_max_3d = max(float(meta.get("flim") or 5.0), max_f_obs * 1.15)
                res_tri = 18 if "Wang 2026" in interaccion_norm else 24
                x_lin = np.linspace(0.0, x_max, res_tri)
                y_lin = np.linspace(0.0, y_max, res_tri)
                X_g, Y_g = np.meshgrid(x_lin, y_lin)
                z_hi_m, z_lo_m = calcular_isoplanos_3d_triple(interaccion_norm, X_g, Y_g, z_lim=z_max_3d)

                superficie_3d = {
                    "es_triple": True,
                    "eje_x": fx,
                    "eje_y": fy,
                    "eje_z": ff,
                    "xlabel": _etiqueta_eje_multi(fx),
                    "ylabel": _etiqueta_eje_multi(fy),
                    "zlabel": _etiqueta_eje_multi(ff),
                    "z_efecto_lbl": meta["z_lbl"],
                    "xlim": round(float(x_max), 3),
                    "ylim": round(float(y_max), 3),
                    "zlim": [0.0, round(float(z_max_3d), 3)],
                    "cmap": meta.get("cmap", "viridis"),
                    "iso_hi": float(meta["iso_hi"]),
                    "iso_lo": float(meta["iso_lo"]),
                    "lbl_hi": meta["lbl_hi"],
                    "lbl_lo": meta["lbl_lo"],
                    "x_mesh": _clean_2d(np.round(X_g, 3)),
                    "y_mesh": _clean_2d(np.round(Y_g, 3)),
                    "z_hi_mesh": _clean_2d(np.round(z_hi_m, 3)),
                    "z_lo_mesh": _clean_2d(np.round(z_lo_m, 3)),
                }

    meta_peeg = meta if meta is not None else {"farmacos": tuple(pd_dict.keys())}
    curvas_p = _estimar_peeg_paralelo_multi(pd_dict, ke0_dict, meta_peeg)
    for lbl_p, arr_p, col_p, ls_p in curvas_p:
        val_t = float(np.interp(t_eval_min, t_arr, arr_p))
        peeg_nsri[lbl_p] = {
            "color": col_p,
            "linestyle": ls_p,
            "valor_en_t": round(val_t, 2) if np.isfinite(val_t) else None,
            "curva": clean_arr(np.round(arr_p, 2)),
        }

    return {
        "tiempo_minutos": np.round(t_arr, 2).tolist(),
        "cp": {k: clean_arr(np.round(v, 3)) for k, v in cp_dict.items()},
        "ce": {k: clean_arr(np.round(v, 3)) for k, v in ce_dict.items()},
        "insev": clean_arr(np.round(insev_arr, 3)) if insev_arr is not None else None,
        "mac": clean_arr(np.round(mac_arr, 3)) if mac_arr is not None else None,
        "pbpk_info": pbpk_info,
        "ingas_por_farmaco": ingas_por_farmaco,
        "mac_por_farmaco": mac_por_farmaco,
        "pbpk_info_por_farmaco": pbpk_info_por_farmaco,
        "interaccion": interaccion_norm,
        "meta_interaccion": meta_interaccion,
        "z_tiempo": clean_arr(np.round(z_arr, 2)),
        "isobolas_radar": isobolas_radar,
        "superficie_3d": superficie_3d,
        "peeg_nsri": peeg_nsri,
    }
