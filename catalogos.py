# =====================================================================
# catalogos.py — Catálogos clínicos, rangos, constantes PBPK y MAC
# Generado fielmente desde TIVA Flow (7 fármacos — v2.2.0, 100% canónico sin llaves legacy)
# =====================================================================
# =====================================================================
# CELDA 2: CATÁLOGO CENTRAL DE FÁRMACOS Y MODELOS (SINGLE SOURCE OF TRUTH)
# =====================================================================

COLOR_PD = '#8e24aa'

PD_CONFIG = {
    'SEF (Scott 1985)': {'lbl': 'SEF (Hz)', 'ylim': (4, 27), 'invert': True},
    'SEF (Scott 1987 / Edad)': {'lbl': 'SEF (Hz)', 'ylim': (4, 27), 'invert': True},
    'SEF (Scott 1991)': {'lbl': 'SEF (Hz)', 'ylim': (4, 27), 'invert': True},
    'SEF (Egan 1996)': {'lbl': 'SEF (Hz)', 'ylim': (4, 27), 'invert': True},
    'SEF (Minto 1997 / Edad)': {'lbl': 'SEF (Hz)', 'ylim': (4, 27), 'invert': True},
    'SEF (Eleveld 2017)': {'lbl': 'SEF (Hz)', 'ylim': (4, 27), 'invert': True},
    'Probabilidad de VAS < 5 al aplicar 20 N (Bae 2020)': {'lbl': 'Probabilidad (%)', 'ylim': (-5, 105), 'invert': False},
    'Poder Theta (Balanza 2022)': {'lbl': 'Poder Theta (dB)', 'ylim': (-15, 15), 'invert': False},
    'Tiempo de Reaccion Auditivo (Balanza 2022)': {'lbl': 'Tiempo de Reacción Auditivo (ms)', 'ylim': (800, 1800), 'invert': False},
    'Ventilacion Minuto Relativa (Mildh 2001)': {'lbl': 'Ventilación Minuto Relativa (%)', 'ylim': (-5, 105), 'invert': True},
    'VM (Mildh 2001)': {'lbl': 'Vol. Minuto (L/min)', 'ylim': (0, 12), 'invert': True},
    'FR (Mildh 2001)': {'lbl': 'Frec. Resp (Resp/min)', 'ylim': (0, 18), 'invert': True},
    'PaCO2 (Mildh 2001)': {'lbl': 'PaCO2 (mmHg)', 'ylim': (35, 80), 'invert': False},
    'Factor de Tolerancia al Estimulo Mecanico (Abad 2022)': {'lbl': 'Tolerancia (Factor)', 'ylim': (1.0, 4.0), 'invert': False},
    'Conservación VM (%) (Jonkman 2018)': {'lbl': 'Conservación VM (%)', 'ylim': (-5, 105), 'invert': True},
    'Prob. Apnea / Depresión VM (%) (Jonkman 2018)': {'lbl': 'Prob. Apnea / Depresión VM (%)', 'ylim': (-5, 105), 'invert': False},
    'Analgesia Nociception Index (ANI) (Navarrete 2025)': {'lbl': 'ANI', 'ylim': (0, 100), 'invert': False},
    'Frecuencia Mediana EEG (Schüttler 1987)': {'lbl': 'Frecuencia Mediana (Hz)', 'ylim': (0, 11), 'invert': True},
    'Presión Arterial Sistólica (Abuhelwa 2022)': {'lbl': 'PAS (mmHg)', 'ylim': (80, 160), 'invert': False},
    'Frecuencia Cardíaca (Abuhelwa 2022)': {'lbl': 'FC (lpm)', 'ylim': (60, 150), 'invert': False},
    'Intensidad Disociativa (Olofsen 2022)': {'lbl': 'Intensidad (%)', 'ylim': (0, 105), 'invert': False},
    'Factor de Tolerancia al Estimulo Mecanico (Olofsen 2022)': {'lbl': 'Tolerancia (Factor)', 'ylim': (1.0, 4.0), 'invert': False},
    'Intensidad Disociativa (Kamp 2021)': {'lbl': 'Intensidad (%)', 'ylim': (0, 105), 'invert': False},
    'Factor de Tolerancia al Estimulo Mecanico (Kamp 2021)': {'lbl': 'Tolerancia (Factor)', 'ylim': (1.0, 4.0), 'invert': False},
    'Nivel de Sedación CHWSS (Herd 2008)': {'lbl': 'Nivel de Sedación (CHWSS)', 'ylim': (-0.5, 5.5), 'invert': True},
    'Probabilidad de llegar al despertar (Herd 2008)': {'lbl': 'Probabilidad de llegar al despertar (%)', 'ylim': (-5, 105), 'invert': True},
    'Indice NoL con Sevoflurano CAM 1 (Cruzat 2024)': {'lbl': 'Índice NoL', 'ylim': (0, 30), 'invert': True},
    'BIS (Jeleazcov 2008)': {'lbl': 'BIS', 'ylim': (0, 100), 'invert': True},
    'BIS (Wiczling 2016)': {'lbl': 'BIS', 'ylim': (0, 100), 'invert': True},
    'BIS (Bienert 2020)': {'lbl': 'BIS', 'ylim': (0, 100), 'invert': True},
    # Propofol (Schnider 1999, White 1999, Coppens 2011 y Eleveld 2018)
    'Probabilidad LOC (Schnider 1999 / Edad)': {'lbl': 'Probabilidad LOC (%)', 'ylim': (-5, 105), 'invert': False},
    'EEG Bifásico CUP (Schnider 1999 / Edad)': {'lbl': 'CUP Propofol (u.a.)', 'ylim': (-0.3, 2.7), 'invert': False},
    'Indice AEP Relativo (White 1999)': {'lbl': 'Índice AEP Relativo (%)', 'ylim': (-5, 105), 'invert': True},
    'Probabilidad de Despertar Temprano (White 1999)': {'lbl': 'Prob. Despertar (%)', 'ylim': (-5, 105), 'invert': True},
    'BIS (Coppens 2011)': {'lbl': 'BIS', 'ylim': (0, 100), 'invert': True},
    'BIS (Coppens-Kataria 2011)': {'lbl': 'BIS', 'ylim': (0, 100), 'invert': True},
    'BIS (Coppens-Absalom 2011)': {'lbl': 'BIS', 'ylim': (0, 100), 'invert': True},
    'BIS (Coppens-Schuttler 2011)': {'lbl': 'BIS', 'ylim': (0, 100), 'invert': True},
    'BIS (Eleveld 2018 / Edad)': {'lbl': 'BIS', 'ylim': (0, 100), 'invert': True},
    'Prob. Tolerancia LMA ΔANI < 20% (Wang 2026)': {'lbl': 'Prob. Tol. LMA ΔANI < 20% (%)', 'ylim': (-5, 105), 'invert': False},
    'PTOL (Hannivoort 2016)': {'lbl': 'Prob. Tol. Laringoscopia PTOL (%)', 'ylim': (-5, 105), 'invert': False},
    'NSRI (Hannivoort 2016)': {'lbl': 'NSRI (0–100)', 'ylim': (-5, 105), 'invert': True},
    # --- Modelos PD aislados de Sevoflurano y Laboratorio Dimensional (desatado) ---
    'LOC (Katoh 1998)': {'lbl': 'Prob. LOC (%)', 'ylim': (-5, 105), 'invert': False},
    'No Movimiento (Katoh 1998)': {'lbl': 'Prob. No Movimiento (%)', 'ylim': (-5, 105), 'invert': False},
    'No Movimiento (Katoh 1999)': {'lbl': 'Prob. No Movimiento (%)', 'ylim': (-5, 105), 'invert': False},
    'No ↑ FC/MAP 15% (Katoh 1999)': {'lbl': 'Prob. No ↑ FC/MAP 15% (%)', 'ylim': (-5, 105), 'invert': False},
    'No Movimiento (Vereecke 2013)': {'lbl': 'Prob. No Movimiento (%)', 'ylim': (-5, 105), 'invert': False},
    'No ↑ FC/PAS 15% (Vereecke 2013)': {'lbl': 'Prob. No ↑ FC/PAS 15% (%)', 'ylim': (-5, 105), 'invert': False},
    'BIS (Olofsen 1999)': {'lbl': 'BIS', 'ylim': (0, 100), 'invert': True},
    'SEF (Olofsen 1999)': {'lbl': 'SEF 95% (Hz)', 'ylim': (0, 30), 'invert': True},
    'SEF95 (Rehberg 1999)': {'lbl': 'SEF 95% (Hz)', 'ylim': (0, 30), 'invert': True},
    'BIS (Kreuer 2009 / Edad)': {'lbl': 'BIS', 'ylim': (0, 100), 'invert': True},
    'Narcotrend (Kreuer 2009 / Edad)': {'lbl': 'Narcotrend (NCT)', 'ylim': (0, 100), 'invert': True},
    'BIS (Manyam 2007)': {'lbl': 'BIS', 'ylim': (0, 100), 'invert': True},
    'BIS pre-Laringoscopia (Heyse 2014)': {'lbl': 'BIS', 'ylim': (0, 100), 'invert': True},
    'BIS post-Laringoscopia (Heyse 2014)': {'lbl': 'BIS', 'ylim': (0, 100), 'invert': True},
    'SE pre-Laringoscopia (Heyse 2014)': {'lbl': 'State Entropy (SE)', 'ylim': (0, 100), 'invert': True},
    'SE post-Laringoscopia (Heyse 2014)': {'lbl': 'State Entropy (SE)', 'ylim': (0, 100), 'invert': True},
    'RE pre-Laringoscopia (Heyse 2014)': {'lbl': 'Response Entropy (RE)', 'ylim': (0, 105), 'invert': True},
    'RE post-Laringoscopia (Heyse 2014)': {'lbl': 'Response Entropy (RE)', 'ylim': (0, 105), 'invert': True},
    'PSI-2 (Kuizenga 2019)': {'lbl': 'PSI-2', 'ylim': (0, 100), 'invert': True},
    'Pérdida de la Conciencia (Kuizenga 2019)': {'lbl': 'Prob. LOC (%)', 'ylim': (-5, 105), 'invert': False},
    'Probabilidad de Tolerar el Estímulo Eléctrico (Kuizenga 2019)': {'lbl': 'Prob. Tol. Eléctrica (%)', 'ylim': (-5, 105), 'invert': False},
    'MOAA/S ≤ 1 (Manyam 2006)': {'lbl': 'Prob. MOAA/S ≤ 1 (%)', 'ylim': (-5, 105), 'invert': False},
    'MOAA/S ≥ 4 (Manyam 2006)': {'lbl': 'Prob. MOAA/S ≥ 4 (%)', 'ylim': (-5, 105), 'invert': False},
    'Tolerancia Laringoscopia (Manyam 2006)': {'lbl': 'Prob. Tol. Laringoscopia (%)', 'ylim': (-5, 105), 'invert': False},
    'Tolerancia Estímulo Mecánico (Manyam 2006)': {'lbl': 'Prob. Tol. Mecánica (%)', 'ylim': (-5, 105), 'invert': False},
    'Tolerancia Estímulo Eléctrico (Manyam 2006)': {'lbl': 'Prob. Tol. Eléctrica (%)', 'ylim': (-5, 105), 'invert': False},
    'Tolerancia Estímulo Térmico (Manyam 2006)': {'lbl': 'Prob. Tol. Térmica (%)', 'ylim': (-5, 105), 'invert': False},
    'MOAA/S ≤ 1 (Johnson 2010)': {'lbl': 'Prob. MOAA/S ≤ 1 (%)', 'ylim': (-5, 105), 'invert': False},
    'MOAA/S ≥ 2 (Johnson 2010)': {'lbl': 'Prob. MOAA/S ≥ 2 (%)', 'ylim': (-5, 105), 'invert': True},
    'Tolerancia Estímulo Mecánico (Johnson 2010)': {'lbl': 'Prob. Tol. Mecánica (%)', 'ylim': (-5, 105), 'invert': False},
    'BIS (Bouillon 2004)': {'lbl': 'BIS', 'ylim': (0, 100), 'invert': True},
    'BIS (Wiczling 2016)': {'lbl': 'BIS', 'ylim': (0, 100), 'invert': True},
    'BIS (Bienert 2020)': {'lbl': 'BIS', 'ylim': (0, 100), 'invert': True},
    'LOC (Bouillon 2004)': {'lbl': 'Prob. LOC (%)', 'ylim': (-5, 105), 'invert': False},
    'Tolerancia Laringoscopia (Bouillon 2004)': {'lbl': 'Prob. Tol. Laringoscopia (%)', 'ylim': (-5, 105), 'invert': False},
    'MOAA/S ≤ 1 (Johnson 2008)': {'lbl': 'Prob. MOAA/S ≤ 1 (%)', 'ylim': (-5, 105), 'invert': False},
    'MOAA/S ≥ 2 (Johnson 2008)': {'lbl': 'Prob. MOAA/S ≥ 2 (%)', 'ylim': (-5, 105), 'invert': True},
    'MOAA/S ≤ 3 (Kern 2004)': {'lbl': 'Prob. MOAA/S ≤ 3 (%)', 'ylim': (-5, 105), 'invert': False},
    'MOAA/S ≥ 4 (Kern 2004)': {'lbl': 'Prob. MOAA/S ≥ 4 (%)', 'ylim': (-5, 105), 'invert': True},
    'Tolerancia Laringoscopia (Kern 2004)': {'lbl': 'Prob. Tol. Laringoscopia (%)', 'ylim': (-5, 105), 'invert': False},
    'Tolerancia Estímulo Mecánico (Kern 2004)': {'lbl': 'Prob. Tol. Mecánica (%)', 'ylim': (-5, 105), 'invert': False},
    'Tolerancia Estímulo Eléctrico (Kern 2004)': {'lbl': 'Prob. Tol. Eléctrica (%)', 'ylim': (-5, 105), 'invert': False},
    'LOC (Smith 1994 / Edad)': {'lbl': 'Prob. LOC (%)', 'ylim': (-5, 105), 'invert': False},
    'No Movimiento (Smith 1994)': {'lbl': 'Prob. No Movimiento (%)', 'ylim': (-5, 105), 'invert': False},
    'No Movimiento (Kazama 1998)': {'lbl': 'Prob. No Movimiento (%)', 'ylim': (-5, 105), 'invert': False},
    'No ↑ PAS 15% (Kazama 1998)': {'lbl': 'Prob. No ↑ PAS 15% (%)', 'ylim': (-5, 105), 'invert': False},
    '↓ PAS 15% (Kazama 1998)': {'lbl': 'Prob. ↓ PAS 15% (%)', 'ylim': (-5, 105), 'invert': False},
    '↓ PAS 30% (Kazama 1998)': {'lbl': 'Prob. ↓ PAS 30% (%)', 'ylim': (-5, 105), 'invert': False},
    '↓ PAS 40% (Kazama 1998)': {'lbl': 'Prob. ↓ PAS 40% (%)', 'ylim': (-5, 105), 'invert': False},
    '↓ FC 15% (Kazama 1998)': {'lbl': 'Prob. ↓ FC 15% (%)', 'ylim': (-5, 105), 'invert': False},
    '↓ FC 30% (Kazama 1998)': {'lbl': 'Prob. ↓ FC 30% (%)', 'ylim': (-5, 105), 'invert': False},
    'LOC (Hui 1995)': {'lbl': 'Prob. LOC (%)', 'ylim': (-5, 105), 'invert': False},
    'Tolerancia Estímulo Eléctrico (Hui 1995)': {'lbl': 'Prob. Tol. Eléctrica (%)', 'ylim': (-5, 105), 'invert': False},
    'CHWSS ≤ 2 (Coulter 2014)': {'lbl': 'Prob. Sedación CHWSS ≤ 2 (%)', 'ylim': (-5, 105), 'invert': False},
    'Tolerancia Estímulo Eléctrico (Coulter 2014)': {'lbl': 'Prob. Tol. Eléctrica (%)', 'ylim': (-5, 105), 'invert': False},
    'Tolerancia Nocicepción Visceral (Shen 2026)': {'lbl': 'Prob. No Movimiento (%)', 'ylim': (-5, 105), 'invert': False},
    'Conservación Ventilación Minuto (Jonkman 2018)': {'lbl': 'Ventilación Preservada (%)', 'ylim': (-5, 105), 'invert': True},
    'BIS con delay (Eleveld 2018 / Edad)': {'lbl': 'BIS', 'ylim': (0, 100), 'invert': True}
}

RANGOS_CLINICOS = {
    'Fentanilo': {
        'Analgesia para URPA (Bae 2020)': (0.7, 1.0),
        'Analgesia procedimientos (Cortínez 2005)': (1.7, 4.1),
        'Mantenimiento con sevoflurano (Tafur 2010)': (1.0, 2.0),
        'Mantenimiento con propofol (Tafur 2010)': (1.0, 2.0),
        'IET con propofol (Tafur 2010)': (2.0, 3.0)
    },
    'Remifentanilo': {
        'Analgesia procedimientos (Cortínez 2005)': (1.8, 3.7),
        'Analgesia procedimientos (Byun 2011)': (3.0, 3.0),
        'IET despierto (Ahmad 2019)': (1.0, 3.0),
        'Extubación (Al-Rifai 2016)': (1.0, 3.0),
        'Mantenimiento con propofol < 50 años (Al-Rifai 2016)': (5.0, 8.0),
        'Mantenimiento con propofol > 50 años (Al-Rifai 2016)': (3.0, 6.0)
    },
    'Ketamina': {
        'Analgesia persistente (Coulter 2014)': (200.0, 600.0),
        'Analgesia quirúrgica satisfactoria (Coulter 2014)': (600.0, 1000.0),
        'Umbral de despertar en monoterapia (Coulter 2014)': (500.0, 500.0)
    },
    'Propofol': {
        'LOC C50 población general (Schnider 1999)': (1.68, 1.68),
        'Inducción en adultos (Marsh 1991)': (4.0, 6.0)
    },
    'Sevoflurano': {
        'MAC-awake aprox. (0.6 %)': (0.5, 0.7),
        'Mantenimiento 0.8–1.2 MAC (1.5–2.4 %)': (1.5, 2.4)
    },
    'Isoflurano': {
        'MAC-awake aprox. (0.4 %)': (0.3, 0.5),
        'Mantenimiento 0.8–1.2 MAC (0.9–1.4 %)': (0.9, 1.4)
    },
    'Desflurano': {
        'MAC-awake aprox. (2.2 %)': (1.8, 2.6),
        'Mantenimiento 0.8–1.2 MAC (5.3–7.9 %)': (5.3, 7.9)
    }
}

CATALOGO_FARMACOS = {
    'Fentanilo': {
        'dilucion_default': 10.0,
        'unidades_bolo': ['ug', 'ug/kg', 'ml'],
        'unidades_infusion': ['ug/min', 'ug/kg/h', 'ml/h', 'gotas/min', 'microgotas/min'],
        'modelos_pk': [
            'Ninguno', 'Scott 1987 (Fijo)', 'Shafer 1990 (Fijo)', 'Shafer 1990 (Peso Corporal Total)',
            'Wiczling 2016 (Fijo)', 'Bienert 2020 (Fijo)',
            'Bae 2020 (Alométrico)', 'Ginsberg 1996 (Pediátrico / Peso Corporal Total y Edad)',
            'Maharaj 2019 (Pediátrico / Alométrico)', 'Cruzat 2024 (Pediátrico / Alométrico)'
        ],
        'opciones_ke0_adulto': [
            'Ninguno', 'Ke0 0.174 (Wiczling 2016)', 'Ke0 0.147 (Scott 1987)',
            'Ke0 0.108 (Scott 1985)', 'Ke0 0.105 (Scott 1991)', 'Ke0 0.105 (Bienert 2020)',
            'Tpeak 4 min (Scott 1987)'
        ],
        'opciones_ke0_pediatrico': ['Ninguno', 'Ke0 0.100 (Jeleazcov 2008)', 'Ke0 0.410 (Cruzat 2024)', 'Tpeak 1 min (Cruzat 2024)'],
        'modelos_pd_adulto': [
            'Ninguno', 'SEF (Scott 1985)', 'SEF (Scott 1987 / Edad)', 'SEF (Scott 1991)',
            'Ventilacion Minuto Relativa (Mildh 2001)', 'FR (Mildh 2001)', 'PaCO2 (Mildh 2001)', 'VM (Mildh 2001)',
            'Probabilidad de VAS < 5 al aplicar 20 N (Bae 2020)',
            'Poder Theta (Balanza 2022)', 'Tiempo de Reaccion Auditivo (Balanza 2022)'
        ],
        'modelos_pd_pediatrico': ['Ninguno', 'Indice NoL con Sevoflurano CAM 1 (Cruzat 2024)'],
        'isobologramas': [
            'Ninguno', 'Propofol ↓ FC 15% (Kazama 1998)', 'Propofol ↓ FC 30% (Kazama 1998)',
            'Propofol LOC (Smith 1994 / Edad)', 'Propofol No Movimiento (Smith 1994)',
            'Propofol No Movimiento (Kazama 1998)', 'Propofol No ↑ PAS 15% (Kazama 1998)',
            'Propofol ↓ PAS 15% (Kazama 1998)', 'Propofol ↓ PAS 30% (Kazama 1998)',
            'Propofol ↓ PAS 40% (Kazama 1998)', 'Propofol Tolerancia LMA ΔANI < 20% (Wang 2026)',
            'Propofol BIS (Jeleazcov 2008)', 'Propofol BIS (Wiczling 2016)', 'Propofol BIS (Bienert 2020)',
            'Remifentanilo BIS (Jeleazcov 2008)',
            'Sevoflurano LOC (Katoh 1998)', 'Sevoflurano No ↑ FC 15% / ↑ MAP 15% (Katoh 1999)',
            'Sevoflurano No ↑ FC 15% / ↑ PAS 15% (Vereecke 2013)', 'Sevoflurano No Movimiento (Katoh 1998)',
            'Sevoflurano No Movimiento (Katoh 1999)', 'Sevoflurano No Movimiento (Vereecke 2013)',
            'Sevoflurano Tolerancia LMA ΔANI < 20% (Wang 2026)'
        ],
        'ventanas_clinicas': ['Ninguno'] + list(RANGOS_CLINICOS['Fentanilo'].keys())
    },
    'Remifentanilo': {
        'dilucion_default': 20.0,
        'unidades_bolo': ['ug', 'ug/kg', 'ml'],
        'unidades_infusion': ['ug/min', 'ug/kg/min', 'ml/h', 'gotas/min', 'microgotas/min'],
        'modelos_pk': [
            'Ninguno', 'Egan 1996 (Fijo)', 'Minto 1997 (Masa corporal magra y Edad)',
            'Rigby-Jones 2007 (Pediátrico / Alométrico)', 'La Colla 2009 (Masa libre de grasa y Edad)',
            'Staschen 2013 (Pediátrico / Alométrico dependiente de peso)',
            'Eleveld 2017 (Propósito General / Alométrico, Edad y Sexo)', 'Kim-Obara-Egan 2017 (Alométrico y Edad)',
            'Ross-Minto 2008 (Pediátrico / Híbrido)'
        ],
        'opciones_ke0_adulto': ['Ninguno', 'Ke0 0.120 (Abad 2022)', 'Ke0 0.433 (Egan 1996)'],
        'opciones_ke0_pediatrico': ['Ninguno', 'Ke0 0.720 (Jeleazcov 2008)'],
        'opciones_ke0': ['Ninguno', 'Ke0 0.120 (Abad 2022)', 'Ke0 0.433 (Egan 1996)', 'Ke0 0.720 (Jeleazcov 2008)'],
        'modelos_pd': [
            'Ninguno', 'SEF (Egan 1996)', 'SEF (Minto 1997 / Edad)',
            'SEF (Eleveld 2017)', 'Factor de Tolerancia al Estimulo Mecanico (Abad 2022)'
        ],
        'isobologramas': [
            'Ninguno', 'Fentanilo BIS (Jeleazcov 2008)',
            'Ketamina Probabilidad de Conservar la Ventilación Minuto (Jonkman 2018)',
            'Propofol BIS (Bouillon 2004)', 'Propofol LOC (Bouillon 2004)',
            'Propofol MOAA/S ≤ 1 (Johnson 2008)', 'Propofol MOAA/S ≤ 3 (Kern 2004)',
            'Propofol MOAA/S ≥ 2 (Johnson 2008)', 'Propofol MOAA/S ≥ 4 (Kern 2004)',
            'Propofol PSI-2 (Kuizenga 2019)', 'Propofol BIS (Jeleazcov 2008)',
            'Propofol Tolerancia al Estimulo Electrico (Kern 2004)', 'Propofol Tolerancia al Estimulo Mecanico (Kern 2004)',
            'Propofol Tolerancia Laringoscopia (Bouillon 2004)', 'Propofol Tolerancia Laringoscopia (Kern 2004)',
            'Sevoflurano BIS (Manyam 2007)', 'Sevoflurano BIS post-Laringoscopia (Heyse 2014)',
            'Sevoflurano BIS pre-Laringoscopia (Heyse 2014)', 'Sevoflurano MOAA/S ≤ 1 (Johnson 2010)',
            'Sevoflurano MOAA/S ≤ 1 (Manyam 2006)', 'Sevoflurano MOAA/S ≥ 2 (Johnson 2010)',
            'Sevoflurano MOAA/S ≥ 4 (Manyam 2006)',
            'Sevoflurano PSI-2 (Kuizenga 2019)',
            'Sevoflurano RE post-Laringoscopia (Heyse 2014)', 'Sevoflurano RE pre-Laringoscopia (Heyse 2014)',
            'Sevoflurano SE post-Laringoscopia (Heyse 2014)', 'Sevoflurano SE pre-Laringoscopia (Heyse 2014)',
            'Sevoflurano Tolerancia al estimulo electrico (Manyam 2006)', 'Sevoflurano Tolerancia al estimulo mecanico (Johnson 2010)',
            'Sevoflurano Tolerancia al estimulo mecanico (Manyam 2006)', 'Sevoflurano Tolerancia al estimulo termico (Manyam 2006)',
            'Sevoflurano Tolerancia Laringoscopia (Manyam 2006)'
        ],
        'ventanas_clinicas': ['Ninguno'] + list(RANGOS_CLINICOS['Remifentanilo'].keys())
    },
    'Ketamina': {
        'dilucion_default': 1000.0,
        'unidades_bolo': ['mg', 'mg/kg', 'ml'],
        'unidades_infusion': ['mg/min', 'mg/kg/h', 'ml/h', 'gotas/min', 'microgotas/min'],
        'modelos_pk': [
            'Ninguno', 'Clements125 1981 (Peso Corporal Total)', 'Clements250 1981 (Peso Corporal Total)',
            'Domino 1982 (Fijo)', 'Domino 1984 (Peso Corporal Total)',
            'Kamp 2020 (Alométrico)', 'Kamp 2020 (Propósito General / Alométrico)',
            'Abuhelwa 2022 (Alométrico)', 'Herd 2007 (Pediátrico / Alométrico)',
            'Herd 2007 (Propósito General / Alométrico)'
        ],
        'opciones_ke0_adulto': ['Ninguno', 'Ke0 0.238 (Navarrete 2025)', 'Tpeak 1.83 min (Navarrete 2025)', 'Ke0 0.0835 (Olofsen 2022)', 'Ke0 0.0568 (Kamp 2021)', 'Ke0 3.78 (Herd 2008)'],
        'opciones_ke0_pediatrico': ['Ninguno', 'Ke0 3.78 (Herd 2008)'],
        'modelos_pd_adulto': [
            'Ninguno', 'Analgesia Nociception Index (ANI) (Navarrete 2025)', 'Frecuencia Mediana EEG (Schüttler 1987)',
            'Presión Arterial Sistólica (Abuhelwa 2022)', 'Frecuencia Cardíaca (Abuhelwa 2022)',
            'Intensidad Disociativa (Olofsen 2022)', 'Factor de Tolerancia al Estimulo Mecanico (Olofsen 2022)',
            'Intensidad Disociativa (Kamp 2021)', 'Factor de Tolerancia al Estimulo Mecanico (Kamp 2021)'
        ],
        'modelos_pd_pediatrico': ['Ninguno', 'Nivel de Sedación CHWSS (Herd 2008)', 'Probabilidad de llegar al despertar (Herd 2008)'],
        'isobologramas': [
            'Ninguno',
            'Propofol Tolerancia a la Nocicepcion Visceral (Shen 2026)',
            'Propofol LOC (Hui 1995)',
            'Propofol Tolerancia al Estímulo Eléctrico (Hui 1995)',
            'Propofol CHWSS ≤ 2 (Coulter 2014)',
            'Propofol Tolerancia al Estimulo Electrico (Coulter 2014)',
            'Remifentanilo Probabilidad de Conservar la Ventilación Minuto (Jonkman 2018)',
            'Sevoflurano No Movimiento (Hamp 2018)'
        ],
        'ventanas_clinicas': ['Ninguno'] + list(RANGOS_CLINICOS['Ketamina'].keys())
    },
    'Propofol': {
        'dilucion_default': 10000.0,
        'unidades_bolo': ['mg', 'mg/kg', 'ml'],
        'unidades_infusion': ['mg/kg/h', 'mg/min', 'ml/h', 'gotas/min', 'microgotas/min'],
        'modelos_pk': [
            'Ninguno',
            'Marsh 1991 (Peso Corporal Total)',
            'Schnider 1998 (Edad, Peso, Altura y LBM)',
            'Kataria 1994 (Pediátrico / Peso Corporal Total y Edad)',
            'Absalom 2005 (Pediátrico / Peso Corporal Total)',
            'Coppens 2011 (Pediátrico / Peso Corporal Total)',
            'Schuttler 2000 Arterial (Propósito General / Peso y Edad)',
            'Schuttler 2000 Venoso (Propósito General / Peso y Edad)',
            'Eleveld 2018 Arterial - Con Opioides (Propósito General)',
            'Eleveld 2018 Arterial - Sin Opioides (Propósito General)',
            'Eleveld 2018 Venoso - Con Opioides (Propósito General)',
            'Eleveld 2018 Venoso - Sin Opioides (Propósito General)'
        ],
        'opciones_ke0_adulto': [
            'Ninguno',
            'Ke0 0.20 (White 1999)',
            'Ke0 0.26 (White 1996)',
            'Ke0 0.456 (Schnider 1999)',
            'Ke0 0.56 (Muñoz-Schnider 2004)',
            'Ke0 0.61 (Thomson 2014)',
            'Ke0 1.21 (Struys 2000)',
            'Tpeak 1.33 min (Muñoz-Adulto 2004)',
            'Tpeak 1.69 min (Schnider 1999)'
        ],
        'opciones_ke0_pediatrico': [
            'Ninguno',
            'Ke0 0.41 (Muñoz-Kataria 2004)',
            'Ke0 0.72 (Coppens-Schuttler 2011)',
            'Ke0 0.79 (Coppens 2011)',
            'Ke0 0.89 (Coppens-Kataria 2011)',
            'Ke0 0.91 (Muñoz-Absalom 2004)',
            'Ke0 1.38 (Coppens-Absalom 2011)',
            'Tpeak 2.20 min (Muñoz-Pediátrico 2004)'
        ],
        'opciones_ke0': [
            'Ninguno',
            'Ke0 0.20 (White 1999)',
            'Ke0 0.26 (White 1996)',
            'Ke0 0.41 (Muñoz-Kataria 2004)',
            'Ke0 0.456 (Schnider 1999)',
            'Ke0 0.56 (Muñoz-Schnider 2004)',
            'Ke0 0.61 (Thomson 2014)',
            'Ke0 0.72 (Coppens-Schuttler 2011)',
            'Ke0 0.79 (Coppens 2011)',
            'Ke0 0.89 (Coppens-Kataria 2011)',
            'Ke0 0.91 (Muñoz-Absalom 2004)',
            'Ke0 1.21 (Struys 2000)',
            'Ke0 1.38 (Coppens-Absalom 2011)',
            'Tpeak 1.33 min (Muñoz-Adulto 2004)',
            'Tpeak 1.69 min (Schnider 1999)',
            'Tpeak 2.20 min (Muñoz-Pediátrico 2004)'
        ],
        'modelos_pd': [
            'Ninguno',
            'Probabilidad LOC (Schnider 1999 / Edad)',
            'EEG Bifásico CUP (Schnider 1999 / Edad)',
            'Indice AEP Relativo (White 1999)',
            'Probabilidad de Despertar Temprano (White 1999)',
            'BIS (Coppens 2011)',
            'BIS (Coppens-Kataria 2011)',
            'BIS (Coppens-Absalom 2011)',
            'BIS (Coppens-Schuttler 2011)',
            'BIS (Eleveld 2018 / Edad)',
            'BIS con delay (Eleveld 2018 / Edad)',
            'PSI-2 (Kuizenga 2019)',
            'Pérdida de la Conciencia (Kuizenga 2019)',
            'Probabilidad de Tolerar el Estímulo Eléctrico (Kuizenga 2019)'
        ],
        'isobologramas': [
            'Ninguno',
            # Fentanilo (13)
            'Fentanilo ↓ FC 15% (Kazama 1998)',
            'Fentanilo ↓ FC 30% (Kazama 1998)',
            'Fentanilo LOC (Smith 1994 / Edad)',
            'Fentanilo No Movimiento (Smith 1994)',
            'Fentanilo No Movimiento (Kazama 1998)',
            'Fentanilo No ↑ PAS 15% (Kazama 1998)',
            'Fentanilo ↓ PAS 15% (Kazama 1998)',
            'Fentanilo ↓ PAS 30% (Kazama 1998)',
            'Fentanilo ↓ PAS 40% (Kazama 1998)',
            'Fentanilo Tolerancia LMA ΔANI < 20% (Wang 2026)',
            'Fentanilo BIS (Jeleazcov 2008)',
            'Fentanilo BIS (Wiczling 2016)',
            'Fentanilo BIS (Bienert 2020)',
            # Remifentanilo (12)
            'Remifentanilo BIS (Bouillon 2004)',
            'Remifentanilo LOC (Bouillon 2004)',
            'Remifentanilo MOAA/S ≤ 1 (Johnson 2008)',
            'Remifentanilo MOAA/S ≤ 3 (Kern 2004)',
            'Remifentanilo MOAA/S ≥ 2 (Johnson 2008)',
            'Remifentanilo MOAA/S ≥ 4 (Kern 2004)',
            'Remifentanilo PSI-2 (Kuizenga 2019)',
            'Remifentanilo BIS (Jeleazcov 2008)',
            'Remifentanilo Tolerancia al Estimulo Electrico (Kern 2004)',
            'Remifentanilo Tolerancia al Estimulo Mecanico (Kern 2004)',
            'Remifentanilo Tolerancia Laringoscopia (Bouillon 2004)',
            'Remifentanilo Tolerancia Laringoscopia (Kern 2004)',
            # Ketamina (5)
            'Ketamina Tolerancia a la Nocicepcion Visceral (Shen 2026)',
            'Ketamina LOC (Hui 1995)',
            'Ketamina Tolerancia al Estímulo Eléctrico (Hui 1995)',
            'Ketamina CHWSS ≤ 2 (Coulter 2014)',
            'Ketamina Tolerancia al Estimulo Electrico (Coulter 2014)',
            # Sevoflurano (1)
            'Sevoflurano Tolerancia LMA ΔANI < 20% (Wang 2026)'
        ],
        'ventanas_clinicas': ['Ninguno'] + list(RANGOS_CLINICOS['Propofol'].keys())
    }
}

for f, data in CATALOGO_FARMACOS.items():
    data['modelos_3d'] = [iso for iso in data['isobologramas'] if 'Hamp' not in iso]


# =====================================================================
# UTILIDADES DE ORDENAMIENTO CANÓNICO (1 FÁRMACO, MULTI-FÁRMACO Y LAB)
# =====================================================================
import re as _re_ord
import unicodedata as _ud_ord


def _norm_txt_ord(texto: str) -> str:
    s = _ud_ord.normalize('NFKD', str(texto))
    s = ''.join(ch for ch in s if not _ud_ord.combining(ch))
    return s.lower().strip()


def _extraer_anio_ord(texto: str) -> int:
    m = _re_ord.findall(r'(?:19|20)\d{2}', str(texto))
    return int(m[0]) if m else 9999


def _texto_sin_anio_ord(texto: str) -> str:
    s = _re_ord.sub(r'\s*\([^)]*(?:19|20)\d{2}[^)]*\)', '', str(texto))
    s = _re_ord.sub(r'(?:19|20)\d{2}', '', s)
    return _norm_txt_ord(s)


def ordenar_por_antiguedad_az(lista: list) -> list:
    """'Ninguno' primero; luego más antiguo arriba -> más nuevo abajo; desempate A -> Z."""
    def _lbl(item):
        return item[0] if isinstance(item, tuple) else str(item)
    ning = [x for x in lista if _lbl(x).strip() == 'Ninguno']
    resto = [x for x in lista if _lbl(x).strip() != 'Ninguno']
    resto.sort(key=lambda x: (_extraer_anio_ord(_lbl(x)), _norm_txt_ord(_lbl(x))))
    return ning + resto


def ordenar_ke0_tpeak(lista: list) -> list:
    """'Ninguno' primero; luego todas las Ke0 (antiguo -> nuevo, A -> Z); abajo todos los Tpeak (antiguo -> nuevo, A -> Z)."""
    def _lbl(item):
        return item[0] if isinstance(item, tuple) else str(item)
    ning = [x for x in lista if _lbl(x).strip() == 'Ninguno']
    ke0s = [x for x in lista if _lbl(x).strip() != 'Ninguno' and ('tpeak' not in _lbl(x).lower())]
    tpeaks = [x for x in lista if _lbl(x).strip() != 'Ninguno' and ('tpeak' in _lbl(x).lower())]
    ke0s.sort(key=lambda x: (_extraer_anio_ord(_lbl(x)), _norm_txt_ord(_lbl(x))))
    tpeaks.sort(key=lambda x: (_extraer_anio_ord(_lbl(x)), _norm_txt_ord(_lbl(x))))
    return ning + ke0s + tpeaks


def ordenar_az_antiguedad(lista: list) -> list:
    """'Ninguno' primero; luego orden alfabético A -> Z (sin año); desempate más antiguo arriba -> más nuevo abajo."""
    def _lbl(item):
        return item[0] if isinstance(item, tuple) else str(item)
    ning = [x for x in lista if _lbl(x).strip() == 'Ninguno']
    resto = [x for x in lista if _lbl(x).strip() != 'Ninguno']
    resto.sort(key=lambda x: (_texto_sin_anio_ord(_lbl(x)), _extraer_anio_ord(_lbl(x)), _norm_txt_ord(_lbl(x))))
    return ning + resto


# --- 5TO FÁRMACO PRINCIPAL: SEVOFLURANO (INHALATORIO etSEV %) ---
_SEVO_ISOS_PRINC = [
    'Ninguno',
    'Fentanilo LOC (Katoh 1998)',
    'Fentanilo No Movimiento (Katoh 1998)',
    'Fentanilo No Movimiento (Katoh 1999)',
    'Fentanilo No ↑ FC 15% / ↑ MAP 15% (Katoh 1999)',
    'Fentanilo No Movimiento (Vereecke 2013)',
    'Fentanilo No ↑ FC 15% / ↑ PAS 15% (Vereecke 2013)',
    'Fentanilo Tolerancia LMA ΔANI < 20% (Wang 2026)',
    'Remifentanilo BIS (Manyam 2007)',
    'Remifentanilo BIS pre-Laringoscopia (Heyse 2014)',
    'Remifentanilo BIS post-Laringoscopia (Heyse 2014)',
    'Remifentanilo SE pre-Laringoscopia (Heyse 2014)',
    'Remifentanilo SE post-Laringoscopia (Heyse 2014)',
    'Remifentanilo RE pre-Laringoscopia (Heyse 2014)',
    'Remifentanilo RE post-Laringoscopia (Heyse 2014)',
    'Remifentanilo PSI-2 (Kuizenga 2019)',
    'Remifentanilo MOAA/S ≤ 1 (Manyam 2006)',
    'Remifentanilo MOAA/S ≥ 4 (Manyam 2006)',
    'Remifentanilo Tolerancia Laringoscopia (Manyam 2006)',
    'Remifentanilo Tolerancia Estímulo Mecánico (Manyam 2006)',
    'Remifentanilo Tolerancia Estímulo Eléctrico (Manyam 2006)',
    'Remifentanilo Tolerancia Estímulo Térmico (Manyam 2006)',
    'Remifentanilo MOAA/S ≤ 1 (Johnson 2010)',
    'Remifentanilo MOAA/S ≥ 2 (Johnson 2010)',
    'Remifentanilo Tolerancia Estímulo Mecánico (Johnson 2010)',
    'Remifentanilo PTOL (Hannivoort 2016)',
    'Remifentanilo NSRI (Hannivoort 2016)',
    'Propofol PTOL (Hannivoort 2016)',
    'Propofol NSRI (Hannivoort 2016)',
    'Propofol Tolerancia LMA ΔANI < 20% (Wang 2026)'
]

CATALOGO_FARMACOS['Sevoflurano'] = {
    'tipo_admin': 'inhalatorio',
    'dilucion_default': 1.0,
    'unidades_bolo': ['%'],
    'unidades_infusion': ['%'],
    'modelos_pk': [
        'Equilibrio inmediato (CeSEV% = etSEV%)',
        'Lerou-Mapleson 2001 (PBPK / Vaporizador)'
    ],
    'opciones_ke0': [
        'Equilibrio inmediato (CeSEV% = etSEV%)',
        'Ke0 0.198 min⁻¹ (Olofsen 1999 BIS)',
        'Ke0 0.224 min⁻¹ (Olofsen 1999 SEF)',
        'Ke0 0.290 min⁻¹ (Rehberg 1999 SEF95)',
        'Ke0 0.240 min⁻¹ (Kreuer 2009 BIS)',
        'Ke0 0.260 min⁻¹ (Kreuer 2009 Narcotrend)'
    ],
    'modelos_pd': [
        'Ninguno',
        'BIS (Olofsen 1999)',
        'SEF (Olofsen 1999)',
        'SEF95 (Rehberg 1999)',
        'BIS (Kreuer 2009 / Edad)',
        'Narcotrend (Kreuer 2009 / Edad)',
        'PSI-2 (Kuizenga 2019)',
        'Pérdida de la Conciencia (Kuizenga 2019)',
        'Probabilidad de Tolerar el Estímulo Eléctrico (Kuizenga 2019)'
    ],
    'isobologramas': list(_SEVO_ISOS_PRINC),
    'ventanas_clinicas': [
        'Ninguno',
        'MAC-awake aprox. (0.6 %)',
        'Mantenimiento 0.8–1.2 MAC (1.5–2.4 %)'
    ],
    'modelos_3d': list(_SEVO_ISOS_PRINC)
}

# --- 6TO Y 7MO FÁRMACO PRINCIPAL: ISOFLURANO Y DESFLURANO (INHALATORIOS) ---
FARMACOS_INHALATORIOS = ('Sevoflurano', 'Isoflurano', 'Desflurano')
INHAL_SIGLAS = {'Sevoflurano': 'SEV', 'Isoflurano': 'ISO', 'Desflurano': 'DES'}


def es_inhalatorio(farmaco: str) -> bool:
    return farmaco in FARMACOS_INHALATORIOS


def sigla_inhalatorio(farmaco: str) -> str:
    return INHAL_SIGLAS.get(farmaco, 'SEV')


CATALOGO_FARMACOS['Isoflurano'] = {
    'dilucion_default': 1.0,
    'unidades_bolo': ['%'],
    'unidades_infusion': ['%'],
    'modelos_pk': [
        'Equilibrio inmediato (CeISO% = etISO%)',
        'Lerou 2001 (PBPK / Vaporizador)'
    ],
    'opciones_ke0': [
        'Equilibrio inmediato (CeISO% = etISO%)',
        'Ke0 0.217 min⁻¹ (Olofsen 1999 BIS)',
        'Ke0 0.301 min⁻¹ (Olofsen 1999 SEF)',
        'Ke0 0.290 min⁻¹ (Rehberg 1999 SEF95)',
        'Ke0 0.160 min⁻¹ (Kreuer 2009 BIS)',
        'Ke0 0.180 min⁻¹ (Kreuer 2009 Narcotrend)'
    ],
    'modelos_pd': [
        'Ninguno',
        'BIS (Olofsen 1999)',
        'SEF (Olofsen 1999)',
        'SEF95 (Rehberg 1999)',
        'BIS (Kreuer 2009 / Edad)',
        'Narcotrend (Kreuer 2009 / Edad)'
    ],
    'isobologramas': ['Ninguno'],
    'ventanas_clinicas': [
        'Ninguno',
        'MAC-awake aprox. (0.4 %)',
        'Mantenimiento 0.8–1.2 MAC (0.9–1.4 %)'
    ],
    'modelos_3d': ['Ninguno']
}

CATALOGO_FARMACOS['Desflurano'] = {
    'dilucion_default': 1.0,
    'unidades_bolo': ['%'],
    'unidades_infusion': ['%'],
    'modelos_pk': [
        'Equilibrio inmediato (CeDES% = etDES%)',
        'Lerou 2001 (PBPK / Vaporizador)'
    ],
    'opciones_ke0': [
        'Equilibrio inmediato (CeDES% = etDES%)',
        'Ke0 0.610 min⁻¹ (Rehberg 1999 SEF95)',
        'Ke0 0.540 min⁻¹ (Kreuer 2009 BIS)',
        'Ke0 0.430 min⁻¹ (Kreuer 2009 Narcotrend)'
    ],
    'modelos_pd': [
        'Ninguno',
        'SEF95 (Rehberg 1999)',
        'BIS (Kreuer 2009 / Edad)',
        'Narcotrend (Kreuer 2009 / Edad)'
    ],
    'isobologramas': ['Ninguno'],
    'ventanas_clinicas': [
        'Ninguno',
        'MAC-awake aprox. (2.2 %)',
        'Mantenimiento 0.8–1.2 MAC (5.3–7.9 %)'
    ],
    'modelos_3d': ['Ninguno']
}

# Sin modelos PD aislados desde isobologramas en el Laboratorio Dimensional
for _f_lab in ('Propofol', 'Remifentanilo', 'Fentanilo', 'Ketamina', 'Sevoflurano', 'Isoflurano', 'Desflurano'):
    CATALOGO_FARMACOS[_f_lab]['modelos_pd_lab_extra'] = []

# Aplicar orden canónico a todo CATALOGO_FARMACOS
for _f_nom, _f_cat in CATALOGO_FARMACOS.items():
    if 'modelos_pk' in _f_cat:
        _f_cat['modelos_pk'] = ordenar_por_antiguedad_az(_f_cat['modelos_pk'])
    for _k_ke0 in ('opciones_ke0', 'opciones_ke0_adulto', 'opciones_ke0_pediatrico'):
        if _k_ke0 in _f_cat and not es_inhalatorio(_f_nom):
            _f_cat[_k_ke0] = ordenar_ke0_tpeak(_f_cat[_k_ke0])
    for _k_pd in ('modelos_pd', 'modelos_pd_adulto', 'modelos_pd_pediatrico', 'modelos_pd_lab_extra'):
        if _k_pd in _f_cat:
            _f_cat[_k_pd] = ordenar_por_antiguedad_az(_f_cat[_k_pd])
    for _k_iso in ('isobologramas', 'modelos_3d'):
        if _k_iso in _f_cat:
            _f_cat[_k_iso] = ordenar_az_antiguedad(_f_cat[_k_iso])

# Preservar orden natural de modelos PK inhalatorios (Equilibrio inmediato primero, PBPK segundo)
CATALOGO_FARMACOS['Sevoflurano']['modelos_pk'] = ['Equilibrio inmediato (CeSEV% = etSEV%)', 'Lerou-Mapleson 2001 (PBPK / Vaporizador)']
CATALOGO_FARMACOS['Isoflurano']['modelos_pk']  = ['Equilibrio inmediato (CeISO% = etISO%)', 'Lerou 2001 (PBPK / Vaporizador)']
CATALOGO_FARMACOS['Desflurano']['modelos_pk']  = ['Equilibrio inmediato (CeDES% = etDES%)', 'Lerou 2001 (PBPK / Vaporizador)']

# =====================================================================
# CONSTANTES FISIOLÓGICAS Y FISICOQUÍMICAS PBPK DE AGENTES INHALATORIOS
# Fuentes auditadas (normotermia 37 °C):
# - Fisiología, biometría, circuito circular (ATPD 22 °C / BTPS 37 °C) y
#   coeficientes de partición de Isoflurano y Desflurano (37 °C):
#   Lerou JGC & Booij LHDJ, Br J Anaesth 2001; 86(1):12-28 (Ecs. 10, 22, 27, 28, 43; Tablas 5-7)
# - Coeficientes de partición de Sevoflurano (37 °C) y rangos de vaporizador:
#   Mapleson WW, Anaesthesia 1998; 53:264-272 (Tablas 3 y 5)
# - Ajuste universal de MAC por edad (> 1 año):
#   Mapleson WW, Br J Anaesth 1996; 76:179-185 (Ecs. 1-2, Tabla 2)
# =====================================================================
_PBPK_FISIOLOGIA_COMUN = {
    'circuito': {               # Circuito circular real (Lerou 2001, ATPD 295.15 K)
        'V_I':    2.2,          # L (rama inspiratoria)
        'V_Ea':   1.9,          # L (absorbedor CO2)
        'V_Eb':   2.5,          # L (rama espiratoria + fuelle)
        'K_ADBS': 1.12016       # Factor ATPD -> BTPS (Lerou 2001, Ec. 27)
    },
    'fisiologia': {             # Ecuaciones biométricas (Lerou 2001, Ecs. 22, 28, 43)
        'delta_M': 44.24, 'gamma_M': 0.142,
        'delta_F': 39.00, 'gamma_F': 0.100,
        'R_n': 0.82,
        'av_o2_diff': 0.047,    # Q = VO2 / 0.047 (Ec. 43)
        'f_shunt': 0.05,        # Fracción de shunt pulmonar
        'vd_ml_kg': 2.2         # Espacio muerto anatómico estándar (mL/kg)
    },
    'tejidos': {                # Lerou 2001, Tabla 6: fracción de masa (L/kg) y fracción de Q
        'pulmon':    {'v_frac': 0.0080, 'q_frac': 0.000},
        'rinon':     {'v_frac': 0.0040, 'q_frac': 0.250},
        'corazon':   {'v_frac': 0.0040, 'q_frac': 0.050},
        'cerebro':   {'v_frac': 0.0210, 'q_frac': 0.160},
        'higado':    {'v_frac': 0.0570, 'q_frac': 0.300},
        'musculo':   {'v_frac': 0.4260, 'q_frac': 0.130},
        'conectivo': {'v_frac': 0.2600, 'q_frac': 0.060},
        'grasa':     {'v_frac': 0.1500, 'q_frac': 0.050}
    },
    'sangre': {                 # Lerou 2001, Tabla 7: V_bl = 0.07 * M (fracción de masa)
        'arterial':        0.014000,
        'venoso_grasa':    0.006216,
        'venoso_central':  0.007056,
        'venoso_magro':    0.020384,
        'venoso_visceras': 0.022344
    }
}

INHAL_PBPK_CONSTANTES = {
    'Sevoflurano': {
        **_PBPK_FISIOLOGIA_COMUN,
        'sigla': 'SEV',
        'nombre_modelo_pbpk': 'Lerou-Mapleson 2001 (PBPK / Vaporizador)',
        'etiqueta_ke0_pbpk': 'Equilibrio cerebral fisiológico (Lerou-Mapleson 2001 PBPK)',
        'mac_40': 1.80,             # % a 40 años (Mapleson 1996, Tabla 2 - valor global)
        'mac_slope_b': -0.00269,    # yr^-1 (Mapleson 1996, Ec. 1; ~6 % por década, edad > 1 año)
        'mac_ref_age': 40.0,        # años
        'dial_max_pct': 8.0,        # % máximo estándar del vaporizador (Mapleson 1998, Tabla 5)
        'vapor_l_por_ml_liq': 0.184,# L vapor / mL líquido a 22 °C (1 atm)
        'lambda_bg': 0.68,          # Coef. partición sangre/gas a 37 °C (Mapleson 1998, Tabla 3)
        'lambda_tg': {              # Coef. partición tejido/gas a 37 °C (Mapleson 1998, Tabla 3)
            'pulmon':   1.3,
            'cerebro':  1.2,
            'visceras': 2.0,
            'musculo':  2.0,
            'grasa':    40.0
        },
        'lambda_tb': {              # Coef. partición tejido/sangre = lambda_tg / lambda_bg
            'pulmon':    1.3  / 0.68,
            'rinon':     2.0  / 0.68,
            'corazon':   2.0  / 0.68,
            'cerebro':   1.2  / 0.68,
            'higado':    2.0  / 0.68,
            'musculo':   2.0  / 0.68,
            'conectivo': 2.0  / 0.68,
            'grasa':     40.0 / 0.68
        },
        'defaults_evento': {
            'dial': 2.5, 'fgf': 2.0, 'fr': 12.0, 'tv': 500.0
        }
    },
    'Isoflurano': {
        **_PBPK_FISIOLOGIA_COMUN,
        'sigla': 'ISO',
        'nombre_modelo_pbpk': 'Lerou 2001 (PBPK / Vaporizador)',
        'etiqueta_ke0_pbpk': 'Equilibrio cerebral fisiológico (Lerou 2001 PBPK)',
        'mac_40': 1.17,             # % a 40 años (Mapleson 1996, Tabla 2 - valor global)
        'mac_slope_b': -0.00269,    # yr^-1 (Mapleson 1996, Ec. 1; edad > 1 año)
        'mac_ref_age': 40.0,        # años
        'dial_max_pct': 5.0,        # % máximo estándar del vaporizador (Mapleson 1998, Tabla 5)
        'vapor_l_por_ml_liq': 0.196,# L vapor / mL líquido a 22 °C (1 atm, Laster 1994)
        'lambda_bg': 1.50,          # Coef. partición sangre/gas a 37 °C (Lerou 2001, Tabla 5)
        'lambda_tg': {              # Coef. partición tejido/gas = lambda_tb * lambda_bg
            'pulmon':   1.1  * 1.50,
            'cerebro':  2.4  * 1.50,
            'visceras': 2.3  * 1.50,
            'musculo':  1.5  * 1.50,
            'grasa':    63.0 * 1.50
        },
        'lambda_tb': {              # Coef. partición tejido/sangre a 37 °C (Lerou 2001, Tabla 5)
            'pulmon':    1.1,
            'rinon':     1.3,
            'corazon':   1.5,
            'cerebro':   2.4,
            'higado':    2.3,
            'musculo':   1.5,
            'conectivo': 2.0,
            'grasa':     63.0
        },
        'defaults_evento': {
            'dial': 1.5, 'fgf': 2.0, 'fr': 12.0, 'tv': 500.0
        }
    },
    'Desflurano': {
        **_PBPK_FISIOLOGIA_COMUN,
        'sigla': 'DES',
        'nombre_modelo_pbpk': 'Lerou 2001 (PBPK / Vaporizador)',
        'etiqueta_ke0_pbpk': 'Equilibrio cerebral fisiológico (Lerou 2001 PBPK)',
        'mac_40': 6.60,             # % a 40 años (Mapleson 1996, Tabla 2 - valor global)
        'mac_slope_b': -0.00269,    # yr^-1 (Mapleson 1996, Ec. 1; edad > 1 año)
        'mac_ref_age': 40.0,        # años
        'dial_max_pct': 18.0,       # % máximo estándar del vaporizador (Mapleson 1998, Tabla 5)
        'vapor_l_por_ml_liq': 0.211,# L vapor / mL líquido a 22 °C (1 atm, Laster 1994)
        'lambda_bg': 0.52,          # Coef. partición sangre/gas a 37 °C (Lerou 2001, Tabla 5)
        'lambda_tg': {              # Coef. partición tejido/gas = lambda_tb * lambda_bg
            'pulmon':   1.30  * 0.52,
            'cerebro':  1.04  * 0.52,
            'visceras': 1.06  * 0.52,
            'musculo':  1.81  * 0.52,
            'grasa':    23.08 * 0.52
        },
        'lambda_tb': {              # Coef. partición tejido/sangre a 37 °C (Lerou 2001, Tabla 5)
            'pulmon':    1.30,
            'rinon':     0.77,
            'corazon':   1.04,
            'cerebro':   1.04,
            'higado':    1.06,
            'musculo':   1.81,
            'conectivo': 1.40,
            'grasa':     23.08
        },
        'defaults_evento': {
            'dial': 6.0, 'fgf': 2.0, 'fr': 12.0, 'tv': 500.0
        }
    }
}

# Alias retrocompatible para Sevoflurano (2+ Fármacos y llamadas legadas)
SEVO_PBPK_CONSTANTES = INHAL_PBPK_CONSTANTES['Sevoflurano']


def calcular_mac_inhalatorio_mapleson(edad, farmaco='Sevoflurano'):
    '''
    Calcula la MAC ajustada por edad (normotermia 37 °C) para Sevoflurano, Isoflurano
    o Desflurano según Mapleson WW, Br J Anaesth 1996; 76:179-185 (Ecs. 1-2, Tabla 2).
    Válida para edad > 1 año; para edad <= 1 año se acota a 1 año.
    '''
    edad_eff = max(1.0, float(edad))
    c = INHAL_PBPK_CONSTANTES.get(farmaco, SEVO_PBPK_CONSTANTES)
    return c['mac_40'] * (10.0 ** (c['mac_slope_b'] * (edad_eff - c['mac_ref_age'])))


def calcular_mac_sevo_mapleson(edad):
    return calcular_mac_inhalatorio_mapleson(edad, 'Sevoflurano')
# =====================================================================
# ESQUEMA CATEGORIZADO DE SELECTORES UI (1 FÁRMACO) — CONCORDANCIA 1:1 NOTEBOOK/FLUTTER
# =====================================================================
import math as _math_ui


def _fmt_grupo_ui(grupo: str, desplegables: list, nota: str = None) -> dict:
    item = {
        'grupo': grupo,
        'desplegables': [
            {
                'subgrupo': sub_lbl,
                'opciones': [{'label': lbl, 'value': val} for (lbl, val) in opts]
            }
            for (sub_lbl, opts) in desplegables
        ]
    }
    if nota is not None:
        item['nota'] = nota
    return item


def obtener_categorias_ui_1f(med: str, edad: float = 40.0, peso: float = 70.0) -> dict:
    """Devuelve la especificación categorizada (Adulto/Pediátrico + subgrupos clínicos)
    de modelo_pk, ke0_tpeak y pd_modelo para `med`, con valores dinámicos según edad y peso."""
    edad_val = float(edad)
    peso_val = max(1.0, float(peso))

    if med == 'Fentanilo':
        return {
            'modelo_pk': [
                _fmt_grupo_ui('Adulto', [
                    (None, [
                        ('Scott 1987 (Fijo)', 'Scott 1987 (Fijo)'),
                        ('Shafer 1990 (Fijo)', 'Shafer 1990 (Fijo)'),
                        ('Shafer 1990 (Peso Corporal Total)', 'Shafer 1990 (Peso Corporal Total)'),
                        ('Wiczling 2016 (Fijo)', 'Wiczling 2016 (Fijo)'),
                        ('Bae 2020 (Alométrico)', 'Bae 2020 (Alométrico)'),
                        ('Bienert 2020 (Fijo)', 'Bienert 2020 (Fijo)'),
                    ])
                ]),
                _fmt_grupo_ui('Pediátrico', [
                    (None, [
                        ('Ginsberg 1996 (Peso Corporal Total y Edad)', 'Ginsberg 1996 (Pediátrico / Peso Corporal Total y Edad)'),
                        ('Maharaj 2019 (Alométrico)', 'Maharaj 2019 (Pediátrico / Alométrico)'),
                        ('Cruzat 2024 (Alométrico)', 'Cruzat 2024 (Pediátrico / Alométrico)'),
                    ])
                ]),
            ],
            'ke0_tpeak': [
                _fmt_grupo_ui('Adulto', [
                    ('Neurológico', [
                        ('Frecuencia de Borde Espectral: Ke0 = 0.108 (Scott 1985)', 'Ke0 0.108 (Scott 1985)'),
                        ('Frecuencia de Borde Espectral: Ke0 = 0.147 (Scott 1987)', 'Ke0 0.147 (Scott 1987)'),
                        ('Frecuencia de Borde Espectral: Ke0 = 0.105 (Scott 1991)', 'Ke0 0.105 (Scott 1991)'),
                        ('Frecuencia de Borde Espectral: Tpeak = 4 min (Scott 1987)', 'Tpeak 4 min (Scott 1987)'),
                        ('Indice BIS: Ke0 = 0.174 (Wiczling 2016)', 'Ke0 0.174 (Wiczling 2016)'),
                        ('Indice BIS: Ke0 = 0.105 (Bienert 2020)', 'Ke0 0.105 (Bienert 2020)'),
                    ])
                ]),
                _fmt_grupo_ui('Pediátrico', [
                    ('Neurológico', [
                        ('Indice BIS: Ke0 = 0.100 (Jeleazcov 2008)', 'Ke0 0.100 (Jeleazcov 2008)'),
                    ]),
                    ('Nocicepción', [
                        ('Indice NoL: Ke0 = 0.410 (Cruzat 2024 / SEV MAC 1.0)', 'Ke0 0.410 (Cruzat 2024)'),
                        ('Indice NoL: Tpeak = 1 min (Cruzat 2024 / SEV MAC 1.0)', 'Tpeak 1 min (Cruzat 2024)'),
                    ])
                ]),
            ],
            'pd_modelo': [
                _fmt_grupo_ui('Adulto', [
                    ('Neurológico', [
                        ('Frecuencia de Borde Espectral (Scott 1985)', 'SEF (Scott 1985)'),
                        ('Frecuencia de Borde Espectral (Scott 1987 / Edad)', 'SEF (Scott 1987 / Edad)'),
                        ('Frecuencia de Borde Espectral (Scott 1991)', 'SEF (Scott 1991)'),
                        ('Poder Theta (Balanza 2022)', 'Poder Theta (Balanza 2022)'),
                        ('Tiempo de Reaccion Auditivo (Balanza 2022)', 'Tiempo de Reaccion Auditivo (Balanza 2022)'),
                    ]),
                    ('Nocicepción', [
                        ('Probabilidad de Tolerar Dolor Moderado (Bae 2020)', 'Probabilidad de VAS < 5 al aplicar 20 N (Bae 2020)'),
                    ]),
                    ('Respiratorio', [
                        ('Frecuencia Respiratoria (Mildh 2001)', 'FR (Mildh 2001)'),
                        ('Presion parcial de CO2 arterial (Mildh 2001)', 'PaCO2 (Mildh 2001)'),
                        ('Ventilacion Minuto Absoluta (Mildh 2001)', 'VM (Mildh 2001)'),
                        ('Ventilacion Minuto Relativa (Mildh 2001)', 'Ventilacion Minuto Relativa (Mildh 2001)'),
                    ]),
                ]),
                _fmt_grupo_ui('Pediátrico', [
                    ('Nocicepción', [
                        ('Indice NoL (Cruzat 2024 / SEV MAC 1.0)', 'Indice NoL con Sevoflurano CAM 1 (Cruzat 2024)'),
                    ])
                ]),
            ],
        }

    if med == 'Remifentanilo':
        ke0_m = max(0.01, 0.595 - 0.007 * (edad_val - 40.0))
        ke0_e = max(0.01, 1.09 * _math_ui.exp(-0.0289 * (edad_val - 35.0)))
        ke0_a = max(0.01, _math_ui.log(2.0) / (1.16 * ((peso_val / 70.0) ** 0.25)))
        val_m = f'Ke0 {ke0_m:.3f} (Minto 1997 / Edad)'
        val_e = f'Ke0 {ke0_e:.3f} (Eleveld 2017 / Edad)'
        val_a = f'Ke0 {ke0_a:.3f} (Anderson 2019 / Peso)'
        return {
            'modelo_pk': [
                _fmt_grupo_ui('Adulto', [
                    (None, [
                        ('Egan 1996 (Fijo)', 'Egan 1996 (Fijo)'),
                        ('Minto 1997 (Masa Corporal Magra y Edad)', 'Minto 1997 (Masa corporal magra y Edad)'),
                        ('La Colla-Minto 2009 (Masa Libre de Grasa y Edad)', 'La Colla 2009 (Masa libre de grasa y Edad)'),
                        ('Eleveld 2017 (Propósito General 2°GEN)', 'Eleveld 2017 (Propósito General / Alométrico, Edad y Sexo)'),
                        ('Kim-Obara-Egan 2017 (Alométrico y Edad)', 'Kim-Obara-Egan 2017 (Alométrico y Edad)'),
                    ])
                ]),
                _fmt_grupo_ui('Pediátrico', [
                    (None, [
                        ('Rigby-Jones 2007 (Alométrico)', 'Rigby-Jones 2007 (Pediátrico / Alométrico)'),
                        ('Ross-Minto 2008 (Peso Corporal Total y Edad)', 'Ross-Minto 2008 (Pediátrico / Híbrido)'),
                        ('Staschen 2013 (Alométrico)', 'Staschen 2013 (Pediátrico / Alométrico dependiente de peso)'),
                        ('Eleveld 2017 (Propósito General 2°GEN)', 'Eleveld 2017 (Propósito General / Alométrico, Edad y Sexo)'),
                    ])
                ]),
            ],
            'ke0_tpeak': [
                _fmt_grupo_ui('Adulto', [
                    ('Neurológico', [
                        ('Frecuencia de Borde Espectral: Ke0 = 0.433 (Egan 1996)', 'Ke0 0.433 (Egan 1996)'),
                        (f'Frecuencia de Borde Espectral: Ke0 = {ke0_m:.3f} (Minto 1997 / Edad)', val_m),
                        (f'Frecuencia de Borde Espectral: Ke0 = {ke0_e:.3f} (Eleveld 2017 / Edad)', val_e),
                    ]),
                    ('Nocicepción', [
                        ('Factor de Tolerancia al Estimulo Mecanico: Ke0 = 0.120 (Abad 2022)', 'Ke0 0.120 (Abad 2022)'),
                    ])
                ]),
                _fmt_grupo_ui('Pediátrico', [
                    ('Neurológico', [
                        ('Indice BIS: Ke0 = 0.720 (Jeleazcov 2008)', 'Ke0 0.720 (Jeleazcov 2008)'),
                        (f'Frecuencia de Borde Espectral: Ke0 = {ke0_e:.3f} (Eleveld 2017 / Edad)', val_e),
                        (f'Frecuencia de Borde Espectral: Ke0 = {ke0_a:.3f} (Anderson 2019 / Peso Corporal Total)', val_a),
                    ])
                ]),
            ],
            'pd_modelo': [
                _fmt_grupo_ui('Adulto', [
                    ('Neurológico', [
                        ('Frecuencia de Borde Espectral (Egan 1996)', 'SEF (Egan 1996)'),
                        ('Frecuencia de Borde Espectral (Minto 1997 / Edad)', 'SEF (Minto 1997 / Edad)'),
                        ('Frecuencia de Borde Espectral (Eleveld 2017)', 'SEF (Eleveld 2017)'),
                    ]),
                    ('Nocicepción', [
                        ('Factor de Tolerancia al Estimulo Mecanico (Abad 2022)', 'Factor de Tolerancia al Estimulo Mecanico (Abad 2022)'),
                    ]),
                ]),
                _fmt_grupo_ui('Pediátrico', [
                    ('Neurológico', [
                        ('Frecuencia de Borde Espectral (Eleveld 2017)', 'SEF (Eleveld 2017)'),
                    ])
                ]),
            ],
        }

    if med == 'Ketamina':
        return {
            'modelo_pk': [
                _fmt_grupo_ui('Adulto', [
                    (None, [
                        ('Clements125 1981 (Peso Corporal Total)', 'Clements125 1981 (Peso Corporal Total)'),
                        ('Clements250 1981 (Peso Corporal Total)', 'Clements250 1981 (Peso Corporal Total)'),
                        ('Domino 1982 (Fijo)', 'Domino 1982 (Fijo)'),
                        ('Domino 1984 (Peso Corporal Total)', 'Domino 1984 (Peso Corporal Total)'),
                        ('Herd 2007 (Propósito General 1°GEN)', 'Herd 2007 (Propósito General / Alométrico)'),
                        ('Kamp 2020 (Alométrico)', 'Kamp 2020 (Alométrico)'),
                        ('Kamp 2020 (Propósito General 2°GEN)', 'Kamp 2020 (Propósito General / Alométrico)'),
                        ('Abuhelwa 2022 (Alométrico)', 'Abuhelwa 2022 (Alométrico)'),
                    ])
                ]),
                _fmt_grupo_ui('Pediátrico', [
                    (None, [
                        ('Herd 2007 (Alométrico)', 'Herd 2007 (Pediátrico / Alométrico)'),
                        ('Herd 2007 (Propósito General 1°GEN)', 'Herd 2007 (Propósito General / Alométrico)'),
                        ('Kamp 2020 (Propósito General 2°GEN)', 'Kamp 2020 (Propósito General / Alométrico)'),
                    ])
                ]),
            ],
            'ke0_tpeak': [
                _fmt_grupo_ui('Adulto', [
                    ('Neurológico', [
                        ('Intensidad disociativa: Ke0 0.0568 (Kamp 2021)', 'Ke0 0.0568 (Kamp 2021)'),
                        ('Intensidad disociativa: Ke0 0.0835 (Olofsen 2022)', 'Ke0 0.0835 (Olofsen 2022)'),
                    ]),
                    ('Nocicepción', [
                        ('Factor de Tolerancia al Estimulo Mecanico: Ke0 0.0568 (Kamp 2021)', 'Ke0 0.0568 (Kamp 2021)'),
                        ('Factor de Tolerancia al Estimulo Mecanico: Ke0 0.0835 (Olofsen 2022)', 'Ke0 0.0835 (Olofsen 2022)'),
                        ('Indice ANI: Ke0 0.238 (Navarrete 2025)', 'Ke0 0.238 (Navarrete 2025)'),
                        ('Indice ANI: Tpeak 1.83 min (Navarrete 2025)', 'Tpeak 1.83 min (Navarrete 2025)'),
                    ])
                ]),
                _fmt_grupo_ui('Pediátrico', [
                    ('Neurológico', [
                        ('Escala CHWSS: Ke0 3.78 (Herd 2008)', 'Ke0 3.78 (Herd 2008)'),
                        ('Probabilidad de Recuperar la Conciencia: Ke0 3.78 (Herd 2008)', 'Ke0 3.78 (Herd 2008)'),
                    ])
                ]),
            ],
            'pd_modelo': [
                _fmt_grupo_ui('Adulto', [
                    ('Neurológico', [
                        ('Frecuencia Mediana (Schüttler 1987)', 'Frecuencia Mediana EEG (Schüttler 1987)'),
                        ('Intensidad Disociativa (Kamp 2021)', 'Intensidad Disociativa (Kamp 2021)'),
                        ('Intensidad Disociativa (Olofsen 2022)', 'Intensidad Disociativa (Olofsen 2022)'),
                    ]),
                    ('Nocicepción', [
                        ('Indice ANI (Navarrete 2025)', 'Analgesia Nociception Index (ANI) (Navarrete 2025)'),
                        ('Factor de Tolerancia al Estimulo Mecanico (Kamp 2021)', 'Factor de Tolerancia al Estimulo Mecanico (Kamp 2021)'),
                        ('Factor de Tolerancia al Estimulo Mecanico (Olofsen 2022)', 'Factor de Tolerancia al Estimulo Mecanico (Olofsen 2022)'),
                    ]),
                    ('Cardiovascular', [
                        ('Frecuencia Cardíaca (Abuhelwa 2022)', 'Frecuencia Cardíaca (Abuhelwa 2022)'),
                        ('Presión Arterial Sistólica (Abuhelwa 2022)', 'Presión Arterial Sistólica (Abuhelwa 2022)'),
                    ]),
                ]),
                _fmt_grupo_ui('Pediátrico', [
                    ('Neurológico', [
                        ('Escala CHWSS (Herd 2008)', 'Nivel de Sedación CHWSS (Herd 2008)'),
                        ('Probabilidad de Recuperar la Conciencia (Herd 2008)', 'Probabilidad de llegar al despertar (Herd 2008)'),
                    ])
                ]),
            ],
        }

    if med == 'Propofol':
        peso_prop = max(0.5, float(peso))
        ke0_ea = max(0.01, 0.146 * ((peso_prop / 70.0) ** -0.25))
        ke0_ev = max(0.01, 1.24 * ((peso_prop / 70.0) ** -0.25))
        ke0_j = max(0.01, 1.03 * _math_ui.exp(-0.12 * edad_val))
        tp_j = max(0.15, 0.14 * edad_val + 2.08)
        val_ea = f'Ke0 {ke0_ea:.3f} (Eleveld 2018 Arterial / Peso)'
        val_ev = f'Ke0 {ke0_ev:.3f} (Eleveld 2018 Venoso / Peso)'
        val_j = f'Ke0 {ke0_j:.3f} (Jeleazcov 2008 / Edad)'
        val_tp_j = f'Tpeak {tp_j:.2f} min (Jeleazcov 2008 / Edad)'
        return {
            'modelo_pk': [
                _fmt_grupo_ui('Adulto', [
                    (None, [
                        ('Marsh 1991 (Peso Corporal Total)', 'Marsh 1991 (Peso Corporal Total)'),
                        ('Schnider 1998 (Edad, Peso Corporal Total, Altura y Masa Corporal Magra)', 'Schnider 1998 (Edad, Peso, Altura y LBM)'),
                        ('Schuttler Arterial 2000 (Propósito General 1°GEN)', 'Schuttler 2000 Arterial (Propósito General / Peso y Edad)'),
                        ('Schuttler Venoso 2000 (Propósito General 1°GEN)', 'Schuttler 2000 Venoso (Propósito General / Peso y Edad)'),
                        ('Eleveld Arterial con Opioides 2018 (Propósito General 2°GEN)', 'Eleveld 2018 Arterial - Con Opioides (Propósito General)'),
                        ('Eleveld Arterial sin Opioides 2018 (Propósito General 2°GEN)', 'Eleveld 2018 Arterial - Sin Opioides (Propósito General)'),
                        ('Eleveld Venoso con Opioides 2018 (Propósito General 2°GEN)', 'Eleveld 2018 Venoso - Con Opioides (Propósito General)'),
                        ('Eleveld Venoso sin Opioides 2018 (Propósito General 2°GEN)', 'Eleveld 2018 Venoso - Sin Opioides (Propósito General)'),
                    ])
                ]),
                _fmt_grupo_ui('Pediátrico', [
                    (None, [
                        ('Kataria 1994 (Peso Corporal Total y Edad)', 'Kataria 1994 (Pediátrico / Peso Corporal Total y Edad)'),
                        ('Schuttler Arterial 2000 (Propósito General 1°GEN)', 'Schuttler 2000 Arterial (Propósito General / Peso y Edad)'),
                        ('Schuttler Venoso 2000 (Propósito General 1°GEN)', 'Schuttler 2000 Venoso (Propósito General / Peso y Edad)'),
                        ('Absalom 2005 (Peso Corporal Total)', 'Absalom 2005 (Pediátrico / Peso Corporal Total)'),
                        ('Coppens 2011 (Peso Corporal Total)', 'Coppens 2011 (Pediátrico / Peso Corporal Total)'),
                        ('Eleveld Arterial con Opioides 2018 (Propósito General 2°GEN)', 'Eleveld 2018 Arterial - Con Opioides (Propósito General)'),
                        ('Eleveld Arterial sin Opioides 2018 (Propósito General 2°GEN)', 'Eleveld 2018 Arterial - Sin Opioides (Propósito General)'),
                        ('Eleveld Venoso con Opioides 2018 (Propósito General 2°GEN)', 'Eleveld 2018 Venoso - Con Opioides (Propósito General)'),
                        ('Eleveld Venoso sin Opioides 2018 (Propósito General 2°GEN)', 'Eleveld 2018 Venoso - Sin Opioides (Propósito General)'),
                    ])
                ]),
            ],
            'ke0_tpeak': [
                _fmt_grupo_ui('Adulto', [
                    ('Neurológico', [
                        ('Indice AAI: Ke0 = 0.56 (Muñoz-Schnider 2004)', 'Ke0 0.56 (Muñoz-Schnider 2004)'),
                        ('Indice AAI: Tpeak = 1.33 min (Muñoz-Adulto 2004)', 'Tpeak 1.33 min (Muñoz-Adulto 2004)'),
                        ('Indice AEP: Ke0 = 0.26 (White 1996)', 'Ke0 0.26 (White 1996)'),
                        ('Indice AEP: Ke0 = 0.20 (White 1999)', 'Ke0 0.20 (White 1999)'),
                        ('Indice BIS: Ke0 = 1.21 (Struys 2000)', 'Ke0 1.21 (Struys 2000)'),
                        (f'Indice BIS: Ke0 = {ke0_ea:.3f} (Eleveld-Arterial 2018 / Peso Corporal Total)', val_ea),
                        (f'Indice BIS: Ke0 = {ke0_ev:.3f} (Eleveld-Venoso 2018 / Peso Corporal Total)', val_ev),
                        ('Parametro Univariado Canonico: Ke0 = 0.456 (Schnider 1999)', 'Ke0 0.456 (Schnider 1999)'),
                        ('Parametro Univariado Canonico: Tpeak = 1.69 min (Schnider 1999)', 'Tpeak 1.69 min (Schnider 1999)'),
                        ('Tiempo de Reaccion Visual: Ke0 = 0.61 (Thomson 2014)', 'Ke0 0.61 (Thomson 2014)'),
                    ])
                ]),
                _fmt_grupo_ui('Pediátrico', [
                    ('Neurológico', [
                        ('Indice AAI: Ke0 = 0.41 (Muñoz-Kataria 2004)', 'Ke0 0.41 (Muñoz-Kataria 2004)'),
                        ('Indice AAI: Ke0 = 0.91 (Muñoz-Absalom 2004)', 'Ke0 0.91 (Muñoz-Absalom 2004)'),
                        ('Indice AAI: Tpeak = 2.20 min (Muñoz-Pediátrico 2004)', 'Tpeak 2.20 min (Muñoz-Pediátrico 2004)'),
                        ('Indice BIS: Ke0 = 0.79 (Coppens 2011)', 'Ke0 0.79 (Coppens 2011)'),
                        ('Indice BIS: Ke0 = 1.38 (Coppens-Absalom 2011)', 'Ke0 1.38 (Coppens-Absalom 2011)'),
                        ('Indice BIS: Ke0 = 0.89 (Coppens-Kataria 2011)', 'Ke0 0.89 (Coppens-Kataria 2011)'),
                        ('Indice BIS: Ke0 = 0.72 (Coppens-Schuttler 2011)', 'Ke0 0.72 (Coppens-Schuttler 2011)'),
                        (f'Indice BIS: Ke0 = {ke0_ea:.3f} (Eleveld-Arterial 2018 / Peso Corporal Total)', val_ea),
                        (f'Indice BIS: Ke0 = {ke0_ev:.3f} (Eleveld-Venoso 2018 / Peso Corporal Total)', val_ev),
                        (f'Indice BIS: Ke0 = {ke0_j:.3f} (Jeleazcov 2008 / Edad)', val_j),
                        (f'Indice BIS: Tpeak = {tp_j:.2f} min (Jeleazcov 2008 / Edad)', val_tp_j),
                    ])
                ]),
            ],
            'pd_modelo': [
                _fmt_grupo_ui('Adulto', [
                    ('Neurológico', [
                        ('Indice AEP Relativo (White 1999)', 'Indice AEP Relativo (White 1999)'),
                        ('Indice BIS (Eleveld 2018 / Edad)', 'BIS (Eleveld 2018 / Edad)'),
                        ('Indice BIS con delay (Eleveld 2018 / Edad)', 'BIS con delay (Eleveld 2018 / Edad)'),
                        ('Indice PSI-2 (Kuizenga 2019)', 'PSI-2 (Kuizenga 2019)'),
                        ('Parametro Univariado Canonico (Schnider 1999 / Edad)', 'EEG Bifásico CUP (Schnider 1999 / Edad)'),
                        ('Probabilidad Perder la Conciencia (Kuizenga 2019)', 'Pérdida de la Conciencia (Kuizenga 2019)'),
                        ('Probabilidad Perder la Conciencia (Schnider 1999 / Edad)', 'Probabilidad LOC (Schnider 1999 / Edad)'),
                        ('Probabilidad de Recuperar la Conciencia (White 1999)', 'Probabilidad de Despertar Temprano (White 1999)'),
                    ]),
                    ('Nocicepción', [
                        ('Probabilidad de Tolerar el Estímulo Eléctrico (Kuizenga 2019)', 'Probabilidad de Tolerar el Estímulo Eléctrico (Kuizenga 2019)'),
                    ]),
                ]),
                _fmt_grupo_ui('Pediátrico', [
                    ('Neurológico', [
                        ('Indice BIS (Coppens 2011)', 'BIS (Coppens 2011)'),
                        ('Indice BIS (Coppens-Absalom 2011)', 'BIS (Coppens-Absalom 2011)'),
                        ('Indice BIS (Coppens-Kataria 2011)', 'BIS (Coppens-Kataria 2011)'),
                        ('Indice BIS (Coppens-Schuttler 2011)', 'BIS (Coppens-Schuttler 2011)'),
                        ('Indice BIS (Eleveld 2018 / Edad)', 'BIS (Eleveld 2018 / Edad)'),
                        ('Indice BIS con delay (Eleveld 2018 / Edad)', 'BIS con delay (Eleveld 2018 / Edad)'),
                    ])
                ]),
            ],
        }

    if med == 'Sevoflurano':
        return {
            'modelo_pk': [
                _fmt_grupo_ui('Adulto', [
                    (None, [
                        ('Equilibrio inmediato (CeSEV% = etSEV%)', 'Equilibrio inmediato (CeSEV% = etSEV%)'),
                        ('Lerou-Mapleson 2001 (PBPK / Vaporizador)', 'Lerou-Mapleson 2001 (PBPK / Vaporizador)'),
                    ])
                ]),
                _fmt_grupo_ui('Pediátrico', [
                    (None, [
                        ('Lerou-Mapleson 2001 (PBPK / Vaporizador)', 'Lerou-Mapleson 2001 (PBPK / Vaporizador)'),
                    ])
                ]),
            ],
            'ke0_tpeak': [
                _fmt_grupo_ui('Adulto', [
                    ('Neurológico', [
                        ('Equilibrio inmediato (CeSEV% = etSEV%)', 'Equilibrio inmediato (CeSEV% = etSEV%)'),
                        ('Frecuencia de Borde Espectral: Ke0 = 0.224 min⁻¹ (Olofsen 1999)', 'Ke0 0.224 min⁻¹ (Olofsen 1999 SEF)'),
                        ('Frecuencia de Borde Espectral: Ke0 = 0.290 min⁻¹ (Rehberg 1999)', 'Ke0 0.290 min⁻¹ (Rehberg 1999 SEF95)'),
                        ('Indice BIS: Ke0 = 0.198 min⁻¹ (Olofsen 1999)', 'Ke0 0.198 min⁻¹ (Olofsen 1999 BIS)'),
                        ('Indice BIS: Ke0 = 0.240 min⁻¹ (Kreuer 2009)', 'Ke0 0.240 min⁻¹ (Kreuer 2009 BIS)'),
                        ('Indice Narcotrend: Ke0 = 0.260 min⁻¹ (Kreuer 2009)', 'Ke0 0.260 min⁻¹ (Kreuer 2009 Narcotrend)'),
                    ])
                ]),
                _fmt_grupo_ui('Pediátrico', [], nota='No aplica'),
            ],
            'pd_modelo': [
                _fmt_grupo_ui('Adulto', [
                    ('Neurológico', [
                        ('Indice BIS (Olofsen 1999)', 'BIS (Olofsen 1999)'),
                        ('Indice BIS (Kreuer 2009 / Edad)', 'BIS (Kreuer 2009 / Edad)'),
                        ('Indice Narcotrend (Kreuer 2009 / Edad)', 'Narcotrend (Kreuer 2009 / Edad)'),
                        ('Indice PSI-2 (Kuizenga 2019)', 'PSI-2 (Kuizenga 2019)'),
                        ('Frecuencia de Borde Espectral (Olofsen 1999)', 'SEF (Olofsen 1999)'),
                        ('Frecuencia de Borde Espectral (Rehberg 1999)', 'SEF95 (Rehberg 1999)'),
                        ('Probabilidad de Perder la Conciencia (Kuizenga 2019)', 'Pérdida de la Conciencia (Kuizenga 2019)'),
                    ]),
                    ('Nocicepción', [
                        ('Probabilidad de Tolerar el Estímulo Eléctrico (Kuizenga 2019)', 'Probabilidad de Tolerar el Estímulo Eléctrico (Kuizenga 2019)'),
                    ]),
                ]),
                _fmt_grupo_ui('Pediátrico', [], nota='Ninguno'),
            ],
        }

    if med == 'Isoflurano':
        return {
            'modelo_pk': [
                _fmt_grupo_ui('Adulto', [
                    (None, [
                        ('Equilibrio inmediato (CeISO% = etISO%)', 'Equilibrio inmediato (CeISO% = etISO%)'),
                        ('Lerou 2001 (PBPK / Vaporizador)', 'Lerou 2001 (PBPK / Vaporizador)'),
                    ])
                ]),
                _fmt_grupo_ui('Pediátrico', [
                    (None, [
                        ('Lerou 2001 (PBPK / Vaporizador)', 'Lerou 2001 (PBPK / Vaporizador)'),
                    ])
                ]),
            ],
            'ke0_tpeak': [
                _fmt_grupo_ui('Adulto', [
                    ('Neurológico', [
                        ('Equilibrio inmediato (CeISO% = etISO%)', 'Equilibrio inmediato (CeISO% = etISO%)'),
                        ('Frecuencia de Borde Espectral: Ke0 = 0.290 min⁻¹ (Rehberg 1999)', 'Ke0 0.290 min⁻¹ (Rehberg 1999 SEF95)'),
                        ('Frecuencia de Borde Espectral: Ke0 = 0.301 min⁻¹ (Olofsen 1999)', 'Ke0 0.301 min⁻¹ (Olofsen 1999 SEF)'),
                        ('Indice BIS: Ke0 = 0.160 min⁻¹ (Kreuer 2009)', 'Ke0 0.160 min⁻¹ (Kreuer 2009 BIS)'),
                        ('Indice BIS: Ke0 = 0.217 min⁻¹ (Olofsen 1999)', 'Ke0 0.217 min⁻¹ (Olofsen 1999 BIS)'),
                        ('Indice Narcotrend: Ke0 = 0.180 min⁻¹ (Kreuer 2009)', 'Ke0 0.180 min⁻¹ (Kreuer 2009 Narcotrend)'),
                    ])
                ]),
                _fmt_grupo_ui('Pediátrico', [], nota='No aplica'),
            ],
            'pd_modelo': [
                _fmt_grupo_ui('Adulto', [
                    ('Neurológico', [
                        ('Indice BIS (Olofsen 1999)', 'BIS (Olofsen 1999)'),
                        ('Indice BIS (Kreuer 2009 / Edad)', 'BIS (Kreuer 2009 / Edad)'),
                        ('Indice Narcotrend (Kreuer 2009 / Edad)', 'Narcotrend (Kreuer 2009 / Edad)'),
                        ('Frecuencia de Borde Espectral (Olofsen 1999)', 'SEF (Olofsen 1999)'),
                        ('Frecuencia de Borde Espectral (Rehberg 1999)', 'SEF95 (Rehberg 1999)'),
                    ]),
                ]),
                _fmt_grupo_ui('Pediátrico', [], nota='Ninguno'),
            ],
        }

    if med == 'Desflurano':
        return {
            'modelo_pk': [
                _fmt_grupo_ui('Adulto', [
                    (None, [
                        ('Equilibrio inmediato (CeDES% = etDES%)', 'Equilibrio inmediato (CeDES% = etDES%)'),
                        ('Lerou 2001 (PBPK / Vaporizador)', 'Lerou 2001 (PBPK / Vaporizador)'),
                    ])
                ]),
                _fmt_grupo_ui('Pediátrico', [
                    (None, [
                        ('Lerou 2001 (PBPK / Vaporizador)', 'Lerou 2001 (PBPK / Vaporizador)'),
                    ])
                ]),
            ],
            'ke0_tpeak': [
                _fmt_grupo_ui('Adulto', [
                    ('Neurológico', [
                        ('Equilibrio inmediato (CeDES% = etDES%)', 'Equilibrio inmediato (CeDES% = etDES%)'),
                        ('Frecuencia de Borde Espectral: Ke0 = 0.610 min⁻¹ (Rehberg 1999)', 'Ke0 0.610 min⁻¹ (Rehberg 1999 SEF95)'),
                        ('Indice BIS: Ke0 = 0.540 min⁻¹ (Kreuer 2009)', 'Ke0 0.540 min⁻¹ (Kreuer 2009 BIS)'),
                        ('Indice Narcotrend: Ke0 = 0.430 min⁻¹ (Kreuer 2009)', 'Ke0 0.430 min⁻¹ (Kreuer 2009 Narcotrend)'),
                    ])
                ]),
                _fmt_grupo_ui('Pediátrico', [], nota='No aplica'),
            ],
            'pd_modelo': [
                _fmt_grupo_ui('Adulto', [
                    ('Neurológico', [
                        ('Indice BIS (Kreuer 2009 / Edad)', 'BIS (Kreuer 2009 / Edad)'),
                        ('Indice Narcotrend (Kreuer 2009 / Edad)', 'Narcotrend (Kreuer 2009 / Edad)'),
                        ('Frecuencia de Borde Espectral (Rehberg 1999)', 'SEF95 (Rehberg 1999)'),
                    ]),
                ]),
                _fmt_grupo_ui('Pediátrico', [], nota='Ninguno'),
            ],
        }

    return {}


def obtener_todas_categorias_ui_1f(edad: float = 40.0, peso: float = 70.0) -> dict:
    """Devuelve el esquema categorizado UI de los 7 fármacos."""
    return {
        med: obtener_categorias_ui_1f(med, edad=edad, peso=peso)
        for med in CATALOGO_FARMACOS
    }
