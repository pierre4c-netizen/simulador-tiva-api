# =====================================================================
# motor_1f.py — Dispatcher 2D, pEEG/NSRI, Evaluador PD y Superficies 3D (1 Fármaco)
# =====================================================================
import numpy as np
from typing import Dict, Any
from farmaco_math import FarmacoMatematica, clean_arr


class IsobolasDispatcher:
    """Enruta la lógica de cálculo de isobologramas 2D hacia FarmacoMatematica."""

    @staticmethod
    def format_eeg_labels(lbl_base: str, r_val: float, ce_curr: float, is_prop: bool = False, titulo: str = '', farmaco: str = '') -> str:
        if np.isnan(r_val) or r_val < 0:
            return f"{lbl_base}"

        try:
            if farmaco == 'Propofol':
                if 'Fentanilo' in titulo:
                    bis_j = FarmacoMatematica.jeleazcov_2008_prop_principal_bis(r_val, ce_curr, 'Fentanilo')
                    bis_w = FarmacoMatematica.wiczling_2016_prop_principal_bis(r_val, ce_curr)
                    bis_b = FarmacoMatematica.bienert_2020_prop_principal_bis(r_val, ce_curr)
                    return f"{lbl_base} (BIS Jel:{bis_j:.0f} | Wic:{bis_w:.0f} | Bie:{bis_b:.0f})"
                elif 'Remifentanilo' in titulo:
                    bis_b = FarmacoMatematica.bouillon_2004_prop_principal_bis(r_val, ce_curr)
                    bis_j = FarmacoMatematica.jeleazcov_2008_prop_principal_bis(r_val, ce_curr, 'Remifentanilo')
                    psi_p = FarmacoMatematica.kuizenga_2019_prop_principal_prob(r_val, ce_curr)
                    nsri_v = FarmacoMatematica.hannivoort_2016_nsri(0.0, ce_curr, r_val)
                    return f"{lbl_base} (BIS Bou:{bis_b:.0f} | Jel:{bis_j:.0f} | PSI:{psi_p:.0f} | NSRI:{nsri_v:.0f})"
                elif 'Sevoflurano' in titulo:
                    nsri_v = FarmacoMatematica.hannivoort_2016_nsri(r_val, ce_curr, 0.0)
                    return f"{lbl_base} (NSRI:{nsri_v:.0f})"
                return f"{lbl_base}"

            if farmaco == 'Fentanilo' and 'Remifentanilo' in titulo:
                bis_j = FarmacoMatematica.jeleazcov_2008_bis(0.0, r_val, ce_curr)
                return f"{lbl_base} (BIS Jel:{bis_j:.0f})"

            if farmaco == 'Remifentanilo' and 'Fentanilo' in titulo:
                bis_j = FarmacoMatematica.jeleazcov_2008_bis(0.0, ce_curr, r_val)
                return f"{lbl_base} (BIS Jel:{bis_j:.0f})"

            if farmaco == 'Sevoflurano':
                if 'Remifentanilo' in titulo:
                    bis_m = FarmacoMatematica.manyam_2007_sevo_principal_bis(r_val, ce_curr)
                    psi_s = FarmacoMatematica.kuizenga_2019_sevo_principal_prob(r_val, ce_curr)
                    nsri_v = FarmacoMatematica.hannivoort_2016_nsri(ce_curr, 0.0, r_val)
                    h = FarmacoMatematica.estimar_heyse_completo(ce_curr, r_val)
                    return (
                        f"{lbl_base} (BIS Man:{bis_m:.0f} | PSI:{psi_s:.0f} | NSRI:{nsri_v:.0f})\n"
                        f"  ↳ Heyse Pre/Po ➔ BIS:{h['BIS_pre']:.0f}/{h['BIS_post']:.0f} "
                        f"SE:{h['SE_pre']:.0f}/{h['SE_post']:.0f} "
                        f"RE:{h['RE_pre']:.0f}/{h['RE_post']:.0f}"
                    )
                elif 'Propofol' in titulo:
                    nsri_v = FarmacoMatematica.hannivoort_2016_nsri(ce_curr, r_val, 0.0)
                    return f"{lbl_base} (NSRI:{nsri_v:.0f})"
                return f"{lbl_base}"

            if is_prop:
                if farmaco == 'Fentanilo':
                    bis_j = FarmacoMatematica.jeleazcov_2008_bis(r_val, 0.0, ce_curr)
                    bis_w = FarmacoMatematica.wiczling_2016_bis(r_val, ce_curr)
                    bis_b = FarmacoMatematica.bienert_2020_bis(r_val, ce_curr)
                    return f"{lbl_base} (BIS Jel:{bis_j:.0f} | Wic:{bis_w:.0f} | Bie:{bis_b:.0f})"
                else:
                    bis_b = FarmacoMatematica.bouillon_2004_bis(r_val, ce_curr)
                    bis_j = FarmacoMatematica.jeleazcov_2008_bis(r_val, ce_curr, 0.0)
                    psi_p = FarmacoMatematica.kuizenga_2019_prob(r_val, 'Propofol', 'PSI', ce_curr)
                    nsri_v = FarmacoMatematica.hannivoort_2016_nsri(0.0, r_val, ce_curr)
                    return f"{lbl_base} (BIS Bou:{bis_b:.0f} | Jel:{bis_j:.0f} | PSI:{psi_p:.0f} | NSRI:{nsri_v:.0f})"
            else:
                bis_m = FarmacoMatematica.estimar_bis_global(r_val, ce_curr)
                psi_s = FarmacoMatematica.kuizenga_2019_prob(r_val, 'Sevoflurano', 'PSI', ce_curr)
                nsri_v = FarmacoMatematica.hannivoort_2016_nsri(r_val, 0.0, ce_curr)
                h = FarmacoMatematica.estimar_heyse_completo(r_val, ce_curr)
                return (
                    f"{lbl_base} (BIS Man:{bis_m:.0f} | PSI:{psi_s:.0f} | NSRI:{nsri_v:.0f})\n"
                    f"  ↳ Heyse Pre/Po ➔ BIS:{h['BIS_pre']:.0f}/{h['BIS_post']:.0f} "
                    f"SE:{h['SE_pre']:.0f}/{h['SE_post']:.0f} "
                    f"RE:{h['RE_pre']:.0f}/{h['RE_post']:.0f}"
                )
        except Exception:
            return f"{lbl_base}"

    @staticmethod
    def _eval_1d_rapido(fn_1d, arr: np.ndarray) -> np.ndarray:
        """Acelera funciones basadas en root_scalar (p. ej. Wang 2026) sobre vectores temporales largos."""
        a = np.asarray(arr, dtype=float)
        if a.size <= 250:
            return np.asarray(fn_1d(a), dtype=float)
        lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
        if hi <= lo:
            val = float(fn_1d(lo))
            return np.full(a.shape, val, dtype=float)
        gx = np.linspace(lo, hi, 220)
        gy = np.asarray(fn_1d(gx), dtype=float)
        valid = ~np.isnan(gy)
        if np.sum(valid) < 2:
            return np.full(a.shape, np.nan, dtype=float)
        return np.interp(a, gx[valid], gy[valid], left=np.nan, right=np.nan)

    @staticmethod
    def calcular_2d(iso_v: str, ce_y: np.ndarray, ce_curr: float, edad: float, farmaco: str) -> Dict[str, Any]:
        res = {
            'titulo': iso_v, 'xlabel': '',
            'x95': np.full_like(ce_y, np.nan, dtype=float), 'x50': np.full_like(ce_y, np.nan, dtype=float),
            'ce_y': ce_y,
            'req_95': np.nan, 'req_50': np.nan,
            'base_95': np.nan, 'base_50': np.nan,
            'c_95': '#7b1fa2', 'c_50': '#ba68c8',
            'lbl_95': 'Isóbola 95%', 'lbl_50': 'Isóbola 50%',
            'req_lbl_95': 'Req 95%', 'req_lbl_50': 'Req 50%',
            'unit': ''
        }

        FM = FarmacoMatematica

        def safe_r(val):
            return max(0.0, float(val)) if not np.isnan(val) else 0.0

        def keep_nan(val):
            return max(0.0, float(val)) if not np.isnan(val) else np.nan

        if farmaco == 'Fentanilo':
            if 'Smith 1994' in iso_v:
                b_50 = max(1.0, 4.9 - 0.09 * (edad - 20)) if 'LOC' in iso_v else 15.2
                b_95 = b_50 * (5.4 / 3.3) if 'LOC' in iso_v else 27.4
                p_val, g_val, c50_f = (0.50, 1.0, 0.75) if 'LOC' in iso_v else (0.95, 1.4, 0.63)
                fr_y = (p_val * ce_y**g_val) / (c50_f**g_val + ce_y**g_val)
                fr_c = (p_val * ce_curr**g_val) / (c50_f**g_val + ce_curr**g_val)
                lbl = 'LOC' if 'LOC' in iso_v else 'No Mov.'
                r95, r50 = b_95 * (1.0 - fr_c), b_50 * (1.0 - fr_c)
                res.update({
                    'x95': b_95 * (1.0 - fr_y), 'x50': b_50 * (1.0 - fr_y),
                    'req_95': r95, 'req_50': r50,
                    'base_95': b_95, 'base_50': b_50,
                    'xlabel': 'Ce Propofol (ug/ml)', 'unit': 'ug/ml',
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels(f'{lbl} 95%', r95, ce_curr, True, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels(f'{lbl} 50%', r50, ce_curr, True, iso_v, farmaco)
                })

            elif 'Kazama 1998' in iso_v:
                ef_map = {
                    '↓ FC 15%': 'Disminución FC 15%', '↓ FC 30%': 'Disminución FC 30%',
                    '↓ PAS 15%': 'Disminución PAS 15%', '↓ PAS 30%': 'Disminución PAS 30%',
                    '↓ PAS 40%': 'Disminución PAS 40%', 'No Movimiento': 'Respuesta Somática',
                    'No ↑ PAS 15%': 'Supresión Aumento PAS 15%'
                }
                ef_str = next((v for k, v in ef_map.items() if k in iso_v), 'Respuesta Somática')
                lbl = next((k for k in ef_map.keys() if k in iso_v), 'Efecto')
                r95 = safe_r(FM.kazama_1998_iso_cprop(ce_curr, 0.95, ef_str))
                r50 = safe_r(FM.kazama_1998_iso_cprop(ce_curr, 0.50, ef_str))
                res.update({
                    'x95': FM.kazama_1998_iso_cprop(ce_y, 0.95, ef_str),
                    'x50': FM.kazama_1998_iso_cprop(ce_y, 0.50, ef_str),
                    'req_95': r95, 'req_50': r50,
                    'base_95': FM.kazama_1998_iso_cprop(0.0, 0.95, ef_str),
                    'base_50': FM.kazama_1998_iso_cprop(0.0, 0.50, ef_str),
                    'xlabel': 'Ce Propofol (ug/ml)', 'unit': 'ug/ml',
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels(f'{lbl} 95%', r95, ce_curr, True, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels(f'{lbl} 50%', r50, ce_curr, True, iso_v, farmaco)
                })

            elif 'Katoh' in iso_v:
                ef_str = 'LOC 1998' if 'LOC' in iso_v else ('Somática 1998' if '1998' in iso_v else ('Somática 1999' if 'Movimiento' in iso_v else 'Simpática 1999'))
                b50 = 0.62 if 'LOC' in iso_v else (1.84 if 'Somática 1998' == ef_str else (1.85 if 'Somática 1999' == ef_str else 4.15))
                b95 = 0.71 if 'LOC' in iso_v else (2.21 if 'Somática 1998' == ef_str else (2.28 if 'Somática 1999' == ef_str else 6.26))
                lbl = 'LOC' if 'LOC' in iso_v else ('No Mov.' if 'Somática' in ef_str else 'Simpática')
                res.update({
                    'x95': FM.katoh_iso_csevo(ce_y, 0.95, ef_str),
                    'x50': FM.katoh_iso_csevo(ce_y, 0.50, ef_str),
                    'req_95': FM.katoh_iso_csevo(ce_curr, 0.95, ef_str),
                    'req_50': FM.katoh_iso_csevo(ce_curr, 0.50, ef_str),
                    'base_95': b95, 'base_50': b50,
                    'xlabel': 'etSEV (%)', 'unit': '%',
                    'req_lbl_95': f'{lbl} 95%', 'req_lbl_50': f'{lbl} 50%'
                })

            elif 'Vereecke 2013' in iso_v:
                is_mov = 'Movimiento' in iso_v
                c50_f, c50_s, gamma, gamma_o = (2.07, 1.73, 6.40, 0.931) if is_mov else (0.43, 4.60, 6.40, 0.931)
                lbl = 'No Mov.' if is_mov else 'No ↑ PAS'
                res.update({
                    'x95': FM.vereecke_iso_cs(ce_y, c50_s, c50_f, gamma_o, gamma, 0.95),
                    'x50': FM.vereecke_iso_cs(ce_y, c50_s, c50_f, gamma_o, gamma, 0.50),
                    'req_95': FM.vereecke_iso_cs(ce_curr, c50_s, c50_f, gamma_o, gamma, 0.95),
                    'req_50': FM.vereecke_iso_cs(ce_curr, c50_s, c50_f, gamma_o, gamma, 0.50),
                    'base_95': (19.0**(1.0 / gamma)) * c50_s, 'base_50': 1.0 * c50_s,
                    'xlabel': 'etSEV (%)', 'unit': '%',
                    'req_lbl_95': f'{lbl} 95%', 'req_lbl_50': f'{lbl} 50%'
                })

            elif 'Wang 2026' in iso_v:
                is_prop = 'Propofol' in iso_v
                c50_m = 9.77 if is_prop else 4.29
                r95 = FM.wang_2026_iso_cm(ce_curr, c50_m, 0.95)
                r50 = FM.wang_2026_iso_cm(ce_curr, c50_m, 0.50)
                res.update({
                    'x95': IsobolasDispatcher._eval_1d_rapido(lambda v: FM.wang_2026_iso_cm(v, c50_m, 0.95), ce_y),
                    'x50': IsobolasDispatcher._eval_1d_rapido(lambda v: FM.wang_2026_iso_cm(v, c50_m, 0.50), ce_y),
                    'req_95': r95, 'req_50': r50,
                    'base_95': FM.wang_2026_iso_cm(0.0, c50_m, 0.95),
                    'base_50': c50_m,
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels('Tol. LMA 95%', r95, ce_curr, True, iso_v, farmaco) if is_prop else 'Req 95%',
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels('Tol. LMA 50%', r50, ce_curr, True, iso_v, farmaco) if is_prop else 'Req 50%',
                    'xlabel': 'Ce Propofol (ug/ml)' if is_prop else 'etSEV (%)',
                    'unit': 'ug/ml' if is_prop else '%'
                })

            elif 'Jeleazcov 2008' in iso_v:
                if 'Remifentanilo' in iso_v:
                    r40 = safe_r(FM.jeleazcov_2008_iso_opioide_opioide(ce_curr, 40.0, 'Fentanilo'))
                    r60 = safe_r(FM.jeleazcov_2008_iso_opioide_opioide(ce_curr, 60.0, 'Fentanilo'))
                    res.update({
                        'x95': FM.jeleazcov_2008_iso_opioide_opioide(ce_y, 40.0, 'Fentanilo'),
                        'x50': FM.jeleazcov_2008_iso_opioide_opioide(ce_y, 60.0, 'Fentanilo'),
                        'req_95': r40, 'req_50': r60,
                        'base_95': FM.jeleazcov_2008_iso_opioide_opioide(0.0, 40.0, 'Fentanilo'),
                        'base_50': FM.jeleazcov_2008_iso_opioide_opioide(0.0, 60.0, 'Fentanilo'),
                        'lbl_95': 'Target BIS 40', 'lbl_50': 'Target BIS 60',
                        'req_lbl_95': IsobolasDispatcher.format_eeg_labels('Req BIS 40', r40, ce_curr, False, iso_v, farmaco),
                        'req_lbl_50': IsobolasDispatcher.format_eeg_labels('Req BIS 60', r60, ce_curr, False, iso_v, farmaco),
                        'xlabel': 'Ce Remifentanilo (ng/ml)', 'unit': 'ng/ml'
                    })
                else:
                    r40 = safe_r(FM.jeleazcov_2008_iso_cprop(ce_curr, 40.0, farmaco))
                    r60 = safe_r(FM.jeleazcov_2008_iso_cprop(ce_curr, 60.0, farmaco))
                    res.update({
                        'x95': FM.jeleazcov_2008_iso_cprop(ce_y, 40.0, farmaco),
                        'x50': FM.jeleazcov_2008_iso_cprop(ce_y, 60.0, farmaco),
                        'req_95': r40, 'req_50': r60,
                        'base_95': FM.jeleazcov_2008_iso_cprop(0.0, 40.0, farmaco),
                        'base_50': FM.jeleazcov_2008_iso_cprop(0.0, 60.0, farmaco),
                        'lbl_95': 'Target BIS 40', 'lbl_50': 'Target BIS 60',
                        'req_lbl_95': IsobolasDispatcher.format_eeg_labels('Req BIS 40', r40, ce_curr, True, iso_v, farmaco),
                        'req_lbl_50': IsobolasDispatcher.format_eeg_labels('Req BIS 60', r60, ce_curr, True, iso_v, farmaco),
                        'xlabel': 'Ce Propofol (ug/ml)', 'unit': 'ug/ml'
                    })

            elif 'Wiczling 2016' in iso_v:
                r40 = safe_r(FM.wiczling_2016_iso_cprop(ce_curr, 40.0))
                r60 = safe_r(FM.wiczling_2016_iso_cprop(ce_curr, 60.0))
                res.update({
                    'x95': FM.wiczling_2016_iso_cprop(ce_y, 40.0),
                    'x50': FM.wiczling_2016_iso_cprop(ce_y, 60.0),
                    'req_95': r40, 'req_50': r60,
                    'base_95': FM.wiczling_2016_iso_cprop(0.0, 40.0),
                    'base_50': FM.wiczling_2016_iso_cprop(0.0, 60.0),
                    'lbl_95': 'Target BIS 40', 'lbl_50': 'Target BIS 60',
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels('Req BIS 40', r40, ce_curr, True, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels('Req BIS 60', r60, ce_curr, True, iso_v, farmaco),
                    'xlabel': 'Ce Propofol (ug/ml)', 'unit': 'ug/ml'
                })

            elif 'Bienert 2020' in iso_v:
                r40 = safe_r(FM.bienert_2020_iso_cprop(ce_curr, 40.0))
                r60 = safe_r(FM.bienert_2020_iso_cprop(ce_curr, 60.0))
                res.update({
                    'x95': FM.bienert_2020_iso_cprop(ce_y, 40.0),
                    'x50': FM.bienert_2020_iso_cprop(ce_y, 60.0),
                    'req_95': r40, 'req_50': r60,
                    'base_95': FM.bienert_2020_iso_cprop(0.0, 40.0),
                    'base_50': FM.bienert_2020_iso_cprop(0.0, 60.0),
                    'lbl_95': 'Target BIS 40', 'lbl_50': 'Target BIS 60',
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels('Req BIS 40', r40, ce_curr, True, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels('Req BIS 60', r60, ce_curr, True, iso_v, farmaco),
                    'xlabel': 'Ce Propofol (ug/ml)', 'unit': 'ug/ml'
                })

        elif farmaco == 'Remifentanilo':
            if 'Kuizenga 2019' in iso_v:
                is_prop = 'Propofol' in iso_v
                f_str = 'Propofol' if is_prop else 'Sevoflurano'
                unit_str = 'ug/ml' if is_prop else '%'

                ef_str = 'PSI'
                tgt1, tgt2 = 25.0, 50.0
                lbl1, lbl2 = 'Target PSI 25', 'Target PSI 50'

                req_arr_1 = FM.kuizenga_2019_iso_c(f_str, ef_str, ce_y, tgt1)
                req_arr_2 = FM.kuizenga_2019_iso_c(f_str, ef_str, ce_y, tgt2)
                req_curr_1 = FM.kuizenga_2019_iso_c(f_str, ef_str, ce_curr, tgt1)
                req_curr_2 = FM.kuizenga_2019_iso_c(f_str, ef_str, ce_curr, tgt2)

                res.update({
                    'x95': req_arr_1, 'x50': req_arr_2,
                    'req_95': req_curr_1, 'req_50': req_curr_2,
                    'base_95': FM.kuizenga_2019_iso_c(f_str, ef_str, 0.0, tgt1),
                    'base_50': FM.kuizenga_2019_iso_c(f_str, ef_str, 0.0, tgt2),
                    'c_95': '#7b1fa2', 'c_50': '#ba68c8',
                    'lbl_95': lbl1, 'lbl_50': lbl2,
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels(f"Req {lbl1}", req_curr_1, ce_curr, is_prop, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels(f"Req {lbl2}", req_curr_2, ce_curr, is_prop, iso_v, farmaco),
                    'xlabel': 'Ce Propofol (ug/ml)' if is_prop else 'etSEV (%)',
                    'unit': unit_str
                })

            elif 'Manyam 2006' in iso_v:
                pm = {
                    '≤ 1': (7.30, 7.84, 0.23, 3.94, 'MOAA/S ≤ 1'),
                    '≥ 4': (4.19, 4.25, 0.28, 0.58, 'MOAA/S ≥ 4'),
                    'mecanico': (3.82, 2.43, 0.54, 1.27, 'Tol. Mecánico'),
                    'termico': (3.38, 1.32, 0.55, 3.47, 'Tol. Térmico'),
                    'electrico': (3.27, 0.97, 0.088, 1.09, 'Tol. Eléctrico'),
                    'Laringoscopia': (3.70, 2.36, 0.54, 1.22, 'Laringoscopia')
                }
                b0, b1, b2, b3, lbl = next((v for k, v in pm.items() if k in iso_v), pm['≤ 1'])
                r50 = safe_r(FM.manyam_iso_cs(ce_curr, b0, b1, b2, b3, 0.50))
                r95 = safe_r(FM.manyam_iso_cs(ce_curr, b0, b1, b2, b3, 0.95))
                res.update({
                    'x95': FM.manyam_iso_cs(ce_y, b0, b1, b2, b3, 0.95),
                    'x50': FM.manyam_iso_cs(ce_y, b0, b1, b2, b3, 0.50),
                    'req_95': r95, 'req_50': r50,
                    'base_95': (b0 + 2.9444) / b1, 'base_50': b0 / b1,
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels(f'{lbl} 95%', r95, ce_curr, False, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels(f'{lbl} 50%', r50, ce_curr, False, iso_v, farmaco),
                    'xlabel': 'etSEV (%)', 'unit': '%'
                })

            elif 'Manyam 2007' in iso_v and 'BIS' in iso_v:
                ec_s, ec_r, alp, n = 2.37, 38.02, 0.52, 1.12
                r40 = safe_r(FM.greco_iso_cs(ce_curr, ec_s, ec_r, alp, n, 0.4, invert=True))
                r60 = safe_r(FM.greco_iso_cs(ce_curr, ec_s, ec_r, alp, n, 0.6, invert=True))
                res.update({
                    'x95': FM.greco_iso_cs(ce_y, ec_s, ec_r, alp, n, 0.4, invert=True),
                    'x50': FM.greco_iso_cs(ce_y, ec_s, ec_r, alp, n, 0.6, invert=True),
                    'req_95': r40, 'req_50': r60,
                    'base_95': ec_s * ((100.0 / 40.0 - 1.0)**(1.0 / n)),
                    'base_50': ec_s * ((100.0 / 60.0 - 1.0)**(1.0 / n)),
                    'lbl_95': 'Target BIS 40', 'lbl_50': 'Target BIS 60',
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels("Req Tgt 40", r40, ce_curr, False, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels("Req Tgt 60", r60, ce_curr, False, iso_v, farmaco),
                    'xlabel': 'etSEV (%)', 'unit': '%'
                })

            elif 'Heyse 2014' in iso_v:
                if 'BIS' in iso_v: e0, gamma, c50_r, c50_s, lbl = 89.5, 1.88, 27.3, (2.29 if 'post' in iso_v else 1.99), 'BIS'
                elif 'SE ' in iso_v: e0, gamma, c50_r, c50_s, lbl = 97.1, 1.87, 16.2, (2.13 if 'post' in iso_v else 1.82), 'SE'
                else: e0, gamma, c50_r, c50_s, lbl = 103.0, 2.08, 18.2, (2.24 if 'post' in iso_v else 1.88), 'RE'
                r40 = safe_r(FM.heyse_2014_iso_csevo(ce_curr, 40.0, e0, c50_s, c50_r, gamma))
                r60 = safe_r(FM.heyse_2014_iso_csevo(ce_curr, 60.0, e0, c50_s, c50_r, gamma))
                res.update({
                    'x95': FM.heyse_2014_iso_csevo(ce_y, 40.0, e0, c50_s, c50_r, gamma),
                    'x50': FM.heyse_2014_iso_csevo(ce_y, 60.0, e0, c50_s, c50_r, gamma),
                    'req_95': r40, 'req_50': r60,
                    'base_95': FM.heyse_2014_iso_csevo(0.0, 40.0, e0, c50_s, c50_r, gamma),
                    'base_50': FM.heyse_2014_iso_csevo(0.0, 60.0, e0, c50_s, c50_r, gamma),
                    'lbl_95': f'Target {lbl} 40', 'lbl_50': f'Target {lbl} 60',
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels(f"Req {lbl} 40", r40, ce_curr, False, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels(f"Req {lbl} 60", r60, ce_curr, False, iso_v, farmaco),
                    'xlabel': 'etSEV (%)', 'unit': '%'
                })

            elif 'Bouillon 2004' in iso_v:
                if 'BIS' in iso_v:
                    r40 = safe_r(FM.bouillon_2004_bis_iso_cprop(ce_curr, 40.0))
                    r60 = safe_r(FM.bouillon_2004_bis_iso_cprop(ce_curr, 60.0))
                    res.update({
                        'x95': FM.bouillon_2004_bis_iso_cprop(ce_y, 40.0),
                        'x50': FM.bouillon_2004_bis_iso_cprop(ce_y, 60.0),
                        'req_95': r40, 'req_50': r60,
                        'base_95': FM.bouillon_2004_bis_iso_cprop(0.0, 40.0),
                        'base_50': FM.bouillon_2004_bis_iso_cprop(0.0, 60.0),
                        'lbl_95': 'Target BIS 40', 'lbl_50': 'Target BIS 60',
                        'req_lbl_95': IsobolasDispatcher.format_eeg_labels('Req BIS 40', r40, ce_curr, True, iso_v, farmaco),
                        'req_lbl_50': IsobolasDispatcher.format_eeg_labels('Req BIS 60', r60, ce_curr, True, iso_v, farmaco),
                        'xlabel': 'Ce Propofol (ug/ml)', 'unit': 'ug/ml'
                    })
                else:
                    ef_str, lbl = ('LOC', 'Hipnosis') if 'LOC' in iso_v else ('Laringoscopia', 'Laringoscopia')
                    r50 = safe_r(FM.bouillon_2004_iso_cprop(ce_curr, 0.50, ef_str))
                    r95 = safe_r(FM.bouillon_2004_iso_cprop(ce_curr, 0.95, ef_str))
                    res.update({
                        'x95': FM.bouillon_2004_iso_cprop(ce_y, 0.95, ef_str),
                        'x50': FM.bouillon_2004_iso_cprop(ce_y, 0.50, ef_str),
                        'req_95': r95, 'req_50': r50,
                        'base_95': FM.bouillon_2004_iso_cprop(0.0, 0.95, ef_str),
                        'base_50': FM.bouillon_2004_iso_cprop(0.0, 0.50, ef_str),
                        'req_lbl_95': IsobolasDispatcher.format_eeg_labels(f'{lbl} 95%', r95, ce_curr, True, iso_v, farmaco),
                        'req_lbl_50': IsobolasDispatcher.format_eeg_labels(f'{lbl} 50%', r50, ce_curr, True, iso_v, farmaco),
                        'xlabel': 'Ce Propofol (ug/ml)', 'unit': 'ug/ml'
                    })

            elif 'Jeleazcov 2008' in iso_v:
                if 'Fentanilo' in iso_v:
                    r40 = safe_r(FM.jeleazcov_2008_iso_opioide_opioide(ce_curr, 40.0, 'Remifentanilo'))
                    r60 = safe_r(FM.jeleazcov_2008_iso_opioide_opioide(ce_curr, 60.0, 'Remifentanilo'))
                    res.update({
                        'x95': FM.jeleazcov_2008_iso_opioide_opioide(ce_y, 40.0, 'Remifentanilo'),
                        'x50': FM.jeleazcov_2008_iso_opioide_opioide(ce_y, 60.0, 'Remifentanilo'),
                        'req_95': r40, 'req_50': r60,
                        'base_95': FM.jeleazcov_2008_iso_opioide_opioide(0.0, 40.0, 'Remifentanilo'),
                        'base_50': FM.jeleazcov_2008_iso_opioide_opioide(0.0, 60.0, 'Remifentanilo'),
                        'lbl_95': 'Target BIS 40', 'lbl_50': 'Target BIS 60',
                        'req_lbl_95': IsobolasDispatcher.format_eeg_labels('Req BIS 40', r40, ce_curr, False, iso_v, farmaco),
                        'req_lbl_50': IsobolasDispatcher.format_eeg_labels('Req BIS 60', r60, ce_curr, False, iso_v, farmaco),
                        'xlabel': 'Ce Fentanilo (ng/ml)', 'unit': 'ng/ml'
                    })
                else:
                    r40 = safe_r(FM.jeleazcov_2008_iso_cprop(ce_curr, 40.0, farmaco))
                    r60 = safe_r(FM.jeleazcov_2008_iso_cprop(ce_curr, 60.0, farmaco))
                    res.update({
                        'x95': FM.jeleazcov_2008_iso_cprop(ce_y, 40.0, farmaco),
                        'x50': FM.jeleazcov_2008_iso_cprop(ce_y, 60.0, farmaco),
                        'req_95': r40, 'req_50': r60,
                        'base_95': FM.jeleazcov_2008_iso_cprop(0.0, 40.0, farmaco),
                        'base_50': FM.jeleazcov_2008_iso_cprop(0.0, 60.0, farmaco),
                        'lbl_95': 'Target BIS 40', 'lbl_50': 'Target BIS 60',
                        'req_lbl_95': IsobolasDispatcher.format_eeg_labels('Req BIS 40', r40, ce_curr, True, iso_v, farmaco),
                        'req_lbl_50': IsobolasDispatcher.format_eeg_labels('Req BIS 60', r60, ce_curr, True, iso_v, farmaco),
                        'xlabel': 'Ce Propofol (ug/ml)', 'unit': 'ug/ml'
                    })

            elif 'Jonkman 2018' in iso_v:
                # Preservar NaN cuando es fisiológicamente imposible rescatar la ventilación a la meta
                r50 = keep_nan(FM.jonkman_remi_principal_iso_ket(ce_curr, 0.50))
                r80 = keep_nan(FM.jonkman_remi_principal_iso_ket(ce_curr, 0.80))
                res.update({
                    'x95': IsobolasDispatcher._eval_1d_rapido(lambda v: FM.jonkman_remi_principal_iso_ket(v, 0.50), ce_y),
                    'x50': IsobolasDispatcher._eval_1d_rapido(lambda v: FM.jonkman_remi_principal_iso_ket(v, 0.80), ce_y),
                    'req_95': r50, 'req_50': r80,
                    'base_95': np.nan, 'base_50': np.nan,
                    'lbl_95': 'Vent. 50%', 'lbl_50': 'Vent. 80%',
                    'req_lbl_95': 'Req Vent 50%', 'req_lbl_50': 'Req Vent 80%',
                    'xlabel': 'Ce Ketamina (ng/ml)', 'unit': 'ng/ml'
                })

            elif 'Kern 2004' in iso_v or 'Johnson' in iso_v:
                is_prop = 'Propofol' in iso_v
                is_waking = '≥ 2' in iso_v or '≥ 4' in iso_v
                if is_prop:
                    if '≤ 3' in iso_v: ec_s, ec_r, alp, n, lbl = 1.8, 12.5, 5.1, 5.8, 'MOAA/S ≤ 3'
                    elif '≥ 4' in iso_v: ec_s, ec_r, alp, n, lbl = 1.8, 12.5, 5.1, 5.8, 'MOAA/S ≥ 4'
                    elif 'Laringoscopia' in iso_v: ec_s, ec_r, alp, n, lbl = 5.60, 48.9, 33.2, 2.2, 'Laringoscopia'
                    elif 'Mecanico' in iso_v: ec_s, ec_r, alp, n, lbl = 4.16, 8.84, 8.2, 8.3, 'Tol. Mecánico'
                    elif 'Electrico' in iso_v: ec_s, ec_r, alp, n, lbl = 4.56, 21.3, 14.7, 6.0, 'Tol. Eléctrico'
                    elif '≤ 1' in iso_v: ec_s, ec_r, alp, n, lbl = 2.2, 33.1, 3.6, 5.0, 'MOAA/S ≤ 1'
                    else: ec_s, ec_r, alp, n, lbl = 1.3, 10.5, 2.8, 3.5, 'MOAA/S ≥ 2'
                else:
                    if 'mecanico' in iso_v.lower(): ec_s, ec_r, alp, n, lbl = 0.89, 1.2, 0.8, 3.1, 'Tol. Mecánico'
                    elif '≥ 2' in iso_v: ec_s, ec_r, alp, n, lbl = 0.78, 50.2, 12.4, 4.4, 'MOAA/S ≥ 2'
                    else: ec_s, ec_r, alp, n, lbl = 0.78, 50.2, 12.4, 4.4, 'MOAA/S ≤ 1'

                K50 = (50.0 / 50.0)**(1.0 / n)
                K95 = (5.0 / 95.0)**(1.0 / n) if is_waking else (95.0 / 5.0)**(1.0 / n)
                r50 = safe_r(FM.greco_iso_cs(ce_curr, ec_s, ec_r, alp, n, 0.50, is_waking))
                r95 = safe_r(FM.greco_iso_cs(ce_curr, ec_s, ec_r, alp, n, 0.95, is_waking))
                res.update({
                    'x95': FM.greco_iso_cs(ce_y, ec_s, ec_r, alp, n, 0.95, is_waking),
                    'x50': FM.greco_iso_cs(ce_y, ec_s, ec_r, alp, n, 0.50, is_waking),
                    'req_95': r95, 'req_50': r50,
                    'base_95': ec_s * K95, 'base_50': ec_s * K50,
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels(f'{lbl} 95%', r95, ce_curr, is_prop, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels(f'{lbl} 50%', r50, ce_curr, is_prop, iso_v, farmaco),
                    'xlabel': 'Ce Propofol (ug/ml)' if is_prop else 'etSEV (%)',
                    'unit': 'ug/ml' if is_prop else '%'
                })

        elif farmaco == 'Ketamina':
            if 'Jonkman 2018' in iso_v:
                r50 = keep_nan(FM.jonkman_keta_principal_iso_remi(ce_curr, 0.50))
                r80 = keep_nan(FM.jonkman_keta_principal_iso_remi(ce_curr, 0.80))
                res.update({
                    'x95': IsobolasDispatcher._eval_1d_rapido(lambda v: FM.jonkman_keta_principal_iso_remi(v, 0.50), ce_y),
                    'x50': IsobolasDispatcher._eval_1d_rapido(lambda v: FM.jonkman_keta_principal_iso_remi(v, 0.80), ce_y),
                    'req_95': r50, 'req_50': r80,
                    'base_95': FM.jonkman_keta_principal_iso_remi(0.0, 0.50),
                    'base_50': FM.jonkman_keta_principal_iso_remi(0.0, 0.80),
                    'lbl_95': 'Vent. 50%', 'lbl_50': 'Vent. 80%',
                    'req_lbl_95': 'Req Vent 50%', 'req_lbl_50': 'Req Vent 80%',
                    'xlabel': 'Ce Remifentanilo (ng/ml)', 'unit': 'ng/ml'
                })

            elif 'Shen 2026' in iso_v:
                r50 = safe_r(FM.shen_2026_iso_cx(ce_curr, 0.50, 'prop'))
                r95 = safe_r(FM.shen_2026_iso_cx(ce_curr, 0.95, 'prop'))
                res.update({
                    'x95': FM.shen_2026_iso_cx(ce_y, 0.95, 'prop'),
                    'x50': FM.shen_2026_iso_cx(ce_y, 0.50, 'prop'),
                    'req_95': r95, 'req_50': r50,
                    'base_95': FM.shen_2026_iso_cx(0.0, 0.95, 'prop'),
                    'base_50': FM.shen_2026_iso_cx(0.0, 0.50, 'prop'),
                    'lbl_95': 'No Movimiento 95%', 'lbl_50': 'No Movimiento 50%',
                    'req_lbl_95': 'Req No Mov. 95%', 'req_lbl_50': 'Req No Mov. 50%',
                    'xlabel': 'Ce Propofol (ug/ml)', 'unit': 'ug/ml'
                })

            elif 'Hui 1995' in iso_v:
                ef_str = 'Tolerancia al Estímulo Eléctrico' if 'Eléctrico' in iso_v else 'LOC'
                lbl = 'Tol. Eléctrica' if 'Eléctrico' in iso_v else 'LOC'
                r50 = safe_r(FM.hui_1995_iso_cx(ce_curr, 0.50, ef_str, 'prop'))
                r95 = safe_r(FM.hui_1995_iso_cx(ce_curr, 0.95, ef_str, 'prop'))
                res.update({
                    'x95': FM.hui_1995_iso_cx(ce_y, 0.95, ef_str, 'prop'),
                    'x50': FM.hui_1995_iso_cx(ce_y, 0.50, ef_str, 'prop'),
                    'req_95': r95, 'req_50': r50,
                    'base_95': FM.hui_1995_iso_cx(0.0, 0.95, ef_str, 'prop'),
                    'base_50': FM.hui_1995_iso_cx(0.0, 0.50, ef_str, 'prop'),
                    'lbl_95': f'{lbl} 95%', 'lbl_50': f'{lbl} 50%',
                    'req_lbl_95': f'Req {lbl} 95%', 'req_lbl_50': f'Req {lbl} 50%',
                    'xlabel': 'Ce Propofol (ug/ml)', 'unit': 'ug/ml'
                })

            elif 'Coulter 2014' in iso_v:
                efecto_str = 'Electrico' if ('Electrico' in iso_v or 'Eléctrico' in iso_v) else 'CHWSS'
                lbl = 'Tol. Eléctrica' if efecto_str == 'Electrico' else 'Sedación'
                r50 = safe_r(FM.coulter_2014_iso_cx(ce_curr, 0.50, efecto_str, 'prop'))
                r95 = safe_r(FM.coulter_2014_iso_cx(ce_curr, 0.95, efecto_str, 'prop'))
                res.update({
                    'x95': FM.coulter_2014_iso_cx(ce_y, 0.95, efecto_str, 'prop'),
                    'x50': FM.coulter_2014_iso_cx(ce_y, 0.50, efecto_str, 'prop'),
                    'req_95': r95, 'req_50': r50,
                    'base_95': FM.coulter_2014_iso_cx(0.0, 0.95, efecto_str, 'prop'),
                    'base_50': FM.coulter_2014_iso_cx(0.0, 0.50, efecto_str, 'prop'),
                    'lbl_95': f'{lbl} 95%', 'lbl_50': f'{lbl} 50%',
                    'req_lbl_95': f'Req {lbl} 95%', 'req_lbl_50': f'Req {lbl} 50%',
                    'xlabel': 'Ce Propofol (ug/ml)', 'unit': 'ug/ml'
                })

            elif 'Hamp 2018' in iso_v:
                r50 = safe_r(FM.hamp_2018_iso_csevo(ce_curr, 0.50))
                res.update({
                    'x95': np.full_like(ce_y, np.nan, dtype=float),
                    'x50': FM.hamp_2018_iso_csevo(ce_y, 0.50),
                    'req_95': np.nan, 'req_50': r50,
                    'base_95': np.nan, 'base_50': 2.2,
                    'lbl_95': 'No Mov. 95% (Sin datos)', 'lbl_50': 'No Mov. 50%',
                    'req_lbl_95': 'Req No Mov. 95% (N/A)', 'req_lbl_50': 'Req No Mov. 50%',
                    'xlabel': 'etSEV (%)', 'unit': '%'
                })

        elif farmaco == 'Propofol':
            # --- PROPOFOL + FENTANILO (13) ---
            if 'Smith 1994' in iso_v:
                ef_str = 'LOC' if 'LOC' in iso_v else 'No Movimiento'
                lbl = 'LOC' if 'LOC' in iso_v else 'No Mov.'
                r95 = keep_nan(FM.smith_1994_prop_principal_iso_fent(ce_curr, 0.95, edad, ef_str))
                r50 = keep_nan(FM.smith_1994_prop_principal_iso_fent(ce_curr, 0.50, edad, ef_str))
                res.update({
                    'x95': FM.smith_1994_prop_principal_iso_fent(ce_y, 0.95, edad, ef_str),
                    'x50': FM.smith_1994_prop_principal_iso_fent(ce_y, 0.50, edad, ef_str),
                    'req_95': r95, 'req_50': r50,
                    'base_95': np.nan, 'base_50': np.nan,
                    'xlabel': 'Ce Fentanilo (ng/ml)', 'unit': 'ng/ml',
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels(f'{lbl} 95%', r95, ce_curr, False, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels(f'{lbl} 50%', r50, ce_curr, False, iso_v, farmaco)
                })

            elif 'Kazama 1998' in iso_v:
                ef_map = {
                    '↓ FC 15%': 'Disminución FC 15%', '↓ FC 30%': 'Disminución FC 30%',
                    '↓ PAS 15%': 'Disminución PAS 15%', '↓ PAS 30%': 'Disminución PAS 30%',
                    '↓ PAS 40%': 'Disminución PAS 40%', 'No Movimiento': 'Respuesta Somática',
                    'No ↑ PAS 15%': 'Supresión Aumento PAS 15%'
                }
                ef_str = next((v for k, v in ef_map.items() if k in iso_v), 'Respuesta Somática')
                lbl = next((k for k in ef_map.keys() if k in iso_v), 'Efecto')
                r95 = keep_nan(FM.kazama_1998_prop_principal_iso_fent(ce_curr, 0.95, ef_str))
                r50 = keep_nan(FM.kazama_1998_prop_principal_iso_fent(ce_curr, 0.50, ef_str))
                res.update({
                    'x95': FM.kazama_1998_prop_principal_iso_fent(ce_y, 0.95, ef_str),
                    'x50': FM.kazama_1998_prop_principal_iso_fent(ce_y, 0.50, ef_str),
                    'req_95': r95, 'req_50': r50,
                    'base_95': FM.kazama_1998_prop_principal_iso_fent(0.0, 0.95, ef_str),
                    'base_50': FM.kazama_1998_prop_principal_iso_fent(0.0, 0.50, ef_str),
                    'xlabel': 'Ce Fentanilo (ng/ml)', 'unit': 'ng/ml',
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels(f'{lbl} 95%', r95, ce_curr, False, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels(f'{lbl} 50%', r50, ce_curr, False, iso_v, farmaco)
                })

            elif 'Wang 2026' in iso_v:
                if 'Sevoflurano' in iso_v:
                    r95 = keep_nan(FM.wang_2026_prop_principal_iso_sevo(ce_curr, 0.95))
                    r50 = keep_nan(FM.wang_2026_prop_principal_iso_sevo(ce_curr, 0.50))
                    res.update({
                        'x95': IsobolasDispatcher._eval_1d_rapido(lambda v: FM.wang_2026_prop_principal_iso_sevo(v, 0.95), ce_y),
                        'x50': IsobolasDispatcher._eval_1d_rapido(lambda v: FM.wang_2026_prop_principal_iso_sevo(v, 0.50), ce_y),
                        'req_95': r95, 'req_50': r50,
                        'base_95': FM.wang_2026_prop_principal_iso_sevo(0.0, 0.95),
                        'base_50': FM.wang_2026_prop_principal_iso_sevo(0.0, 0.50),
                        'req_lbl_95': IsobolasDispatcher.format_eeg_labels('Tol. LMA 95%', r95, ce_curr, False, iso_v, farmaco),
                        'req_lbl_50': IsobolasDispatcher.format_eeg_labels('Tol. LMA 50%', r50, ce_curr, False, iso_v, farmaco),
                        'xlabel': 'etSEV (%)', 'unit': '%'
                    })
                else:
                    r95 = keep_nan(FM.wang_2026_prop_principal_iso_fent(ce_curr, 0.95))
                    r50 = keep_nan(FM.wang_2026_prop_principal_iso_fent(ce_curr, 0.50))
                    res.update({
                        'x95': IsobolasDispatcher._eval_1d_rapido(lambda v: FM.wang_2026_prop_principal_iso_fent(v, 0.95), ce_y),
                        'x50': IsobolasDispatcher._eval_1d_rapido(lambda v: FM.wang_2026_prop_principal_iso_fent(v, 0.50), ce_y),
                        'req_95': r95, 'req_50': r50,
                        'base_95': FM.wang_2026_prop_principal_iso_fent(0.0, 0.95),
                        'base_50': FM.wang_2026_prop_principal_iso_fent(0.0, 0.50),
                        'req_lbl_95': IsobolasDispatcher.format_eeg_labels('Tol. LMA 95%', r95, ce_curr, False, iso_v, farmaco),
                        'req_lbl_50': IsobolasDispatcher.format_eeg_labels('Tol. LMA 50%', r50, ce_curr, False, iso_v, farmaco),
                        'xlabel': 'Ce Fentanilo (ng/ml)', 'unit': 'ng/ml'
                    })

            elif 'Wiczling 2016' in iso_v:
                r40 = keep_nan(FM.wiczling_2016_prop_principal_iso_fent(ce_curr, 40.0))
                r60 = keep_nan(FM.wiczling_2016_prop_principal_iso_fent(ce_curr, 60.0))
                res.update({
                    'x95': FM.wiczling_2016_prop_principal_iso_fent(ce_y, 40.0),
                    'x50': FM.wiczling_2016_prop_principal_iso_fent(ce_y, 60.0),
                    'req_95': r40, 'req_50': r60,
                    'base_95': FM.wiczling_2016_prop_principal_iso_fent(0.0, 40.0),
                    'base_50': FM.wiczling_2016_prop_principal_iso_fent(0.0, 60.0),
                    'lbl_95': 'Target BIS 40', 'lbl_50': 'Target BIS 60',
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels('Req BIS 40', r40, ce_curr, False, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels('Req BIS 60', r60, ce_curr, False, iso_v, farmaco),
                    'xlabel': 'Ce Fentanilo (ng/ml)', 'unit': 'ng/ml'
                })

            elif 'Bienert 2020' in iso_v:
                r40 = keep_nan(FM.bienert_2020_prop_principal_iso_fent(ce_curr, 40.0))
                r60 = keep_nan(FM.bienert_2020_prop_principal_iso_fent(ce_curr, 60.0))
                res.update({
                    'x95': FM.bienert_2020_prop_principal_iso_fent(ce_y, 40.0),
                    'x50': FM.bienert_2020_prop_principal_iso_fent(ce_y, 60.0),
                    'req_95': r40, 'req_50': r60,
                    'base_95': FM.bienert_2020_prop_principal_iso_fent(0.0, 40.0),
                    'base_50': FM.bienert_2020_prop_principal_iso_fent(0.0, 60.0),
                    'lbl_95': 'Target BIS 40', 'lbl_50': 'Target BIS 60',
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels('Req BIS 40', r40, ce_curr, False, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels('Req BIS 60', r60, ce_curr, False, iso_v, farmaco),
                    'xlabel': 'Ce Fentanilo (ng/ml)', 'unit': 'ng/ml'
                })

            elif 'Jeleazcov 2008' in iso_v:
                co_opio = 'Remifentanilo' if 'Remifentanilo' in iso_v else 'Fentanilo'
                r40 = keep_nan(FM.jeleazcov_2008_prop_principal_iso_opioide(ce_curr, 40.0, co_opio))
                r60 = keep_nan(FM.jeleazcov_2008_prop_principal_iso_opioide(ce_curr, 60.0, co_opio))
                res.update({
                    'x95': FM.jeleazcov_2008_prop_principal_iso_opioide(ce_y, 40.0, co_opio),
                    'x50': FM.jeleazcov_2008_prop_principal_iso_opioide(ce_y, 60.0, co_opio),
                    'req_95': r40, 'req_50': r60,
                    'base_95': FM.jeleazcov_2008_prop_principal_iso_opioide(0.0, 40.0, co_opio),
                    'base_50': FM.jeleazcov_2008_prop_principal_iso_opioide(0.0, 60.0, co_opio),
                    'lbl_95': 'Target BIS 40', 'lbl_50': 'Target BIS 60',
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels('Req BIS 40', r40, ce_curr, False, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels('Req BIS 60', r60, ce_curr, False, iso_v, farmaco),
                    'xlabel': f'Ce {co_opio} (ng/ml)', 'unit': 'ng/ml'
                })

            # --- PROPOFOL + REMIFENTANILO (11 restantes + Jeleazcov arriba = 12) ---
            elif 'Bouillon 2004' in iso_v:
                if 'BIS' in iso_v:
                    r40 = keep_nan(FM.bouillon_2004_prop_principal_bis_iso_remi(ce_curr, 40.0))
                    r60 = keep_nan(FM.bouillon_2004_prop_principal_bis_iso_remi(ce_curr, 60.0))
                    res.update({
                        'x95': FM.bouillon_2004_prop_principal_bis_iso_remi(ce_y, 40.0),
                        'x50': FM.bouillon_2004_prop_principal_bis_iso_remi(ce_y, 60.0),
                        'req_95': r40, 'req_50': r60,
                        'base_95': FM.bouillon_2004_prop_principal_bis_iso_remi(0.0, 40.0),
                        'base_50': FM.bouillon_2004_prop_principal_bis_iso_remi(0.0, 60.0),
                        'lbl_95': 'Target BIS 40', 'lbl_50': 'Target BIS 60',
                        'req_lbl_95': IsobolasDispatcher.format_eeg_labels('Req BIS 40', r40, ce_curr, False, iso_v, farmaco),
                        'req_lbl_50': IsobolasDispatcher.format_eeg_labels('Req BIS 60', r60, ce_curr, False, iso_v, farmaco),
                        'xlabel': 'Ce Remifentanilo (ng/ml)', 'unit': 'ng/ml'
                    })
                else:
                    ef_str, lbl = ('LOC', 'Hipnosis') if 'LOC' in iso_v else ('Laringoscopia', 'Laringoscopia')
                    r95 = keep_nan(FM.bouillon_2004_prop_principal_iso_remi(ce_curr, 0.95, ef_str))
                    r50 = keep_nan(FM.bouillon_2004_prop_principal_iso_remi(ce_curr, 0.50, ef_str))
                    res.update({
                        'x95': FM.bouillon_2004_prop_principal_iso_remi(ce_y, 0.95, ef_str),
                        'x50': FM.bouillon_2004_prop_principal_iso_remi(ce_y, 0.50, ef_str),
                        'req_95': r95, 'req_50': r50,
                        'base_95': np.nan, 'base_50': np.nan,
                        'req_lbl_95': IsobolasDispatcher.format_eeg_labels(f'{lbl} 95%', r95, ce_curr, False, iso_v, farmaco),
                        'req_lbl_50': IsobolasDispatcher.format_eeg_labels(f'{lbl} 50%', r50, ce_curr, False, iso_v, farmaco),
                        'xlabel': 'Ce Remifentanilo (ng/ml)', 'unit': 'ng/ml'
                    })

            elif 'Kuizenga 2019' in iso_v:
                r25 = keep_nan(FM.kuizenga_2019_prop_principal_iso_remi(ce_curr, 25.0))
                r50 = keep_nan(FM.kuizenga_2019_prop_principal_iso_remi(ce_curr, 50.0))
                res.update({
                    'x95': FM.kuizenga_2019_prop_principal_iso_remi(ce_y, 25.0),
                    'x50': FM.kuizenga_2019_prop_principal_iso_remi(ce_y, 50.0),
                    'req_95': r25, 'req_50': r50,
                    'base_95': np.nan, 'base_50': np.nan,
                    'lbl_95': 'Target PSI 25', 'lbl_50': 'Target PSI 50',
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels('Req Target PSI 25', r25, ce_curr, False, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels('Req Target PSI 50', r50, ce_curr, False, iso_v, farmaco),
                    'xlabel': 'Ce Remifentanilo (ng/ml)', 'unit': 'ng/ml'
                })

            elif 'Kern 2004' in iso_v or 'Johnson' in iso_v:
                is_waking = '≥ 2' in iso_v or '≥ 4' in iso_v
                if '≤ 3' in iso_v: ec_p, ec_r, alp, n, lbl = 1.8, 12.5, 5.1, 5.8, 'MOAA/S ≤ 3'
                elif '≥ 4' in iso_v: ec_p, ec_r, alp, n, lbl = 1.8, 12.5, 5.1, 5.8, 'MOAA/S ≥ 4'
                elif 'Laringoscopia' in iso_v: ec_p, ec_r, alp, n, lbl = 5.60, 48.9, 33.2, 2.2, 'Laringoscopia'
                elif 'Mecanico' in iso_v: ec_p, ec_r, alp, n, lbl = 4.16, 8.84, 8.2, 8.3, 'Tol. Mecánico'
                elif 'Electrico' in iso_v: ec_p, ec_r, alp, n, lbl = 4.56, 21.3, 14.7, 6.0, 'Tol. Eléctrico'
                elif '≤ 1' in iso_v: ec_p, ec_r, alp, n, lbl = 2.2, 33.1, 3.6, 5.0, 'MOAA/S ≤ 1'
                else: ec_p, ec_r, alp, n, lbl = 1.3, 10.5, 2.8, 3.5, 'MOAA/S ≥ 2'

                K50 = 1.0
                K95 = (5.0 / 95.0)**(1.0 / n) if is_waking else (95.0 / 5.0)**(1.0 / n)
                r95 = keep_nan(FM.greco_prop_principal_iso_co(ce_curr, ec_r, ec_p, alp, n, 0.95, is_waking))
                r50 = keep_nan(FM.greco_prop_principal_iso_co(ce_curr, ec_r, ec_p, alp, n, 0.50, is_waking))
                res.update({
                    'x95': FM.greco_prop_principal_iso_co(ce_y, ec_r, ec_p, alp, n, 0.95, is_waking),
                    'x50': FM.greco_prop_principal_iso_co(ce_y, ec_r, ec_p, alp, n, 0.50, is_waking),
                    'req_95': r95, 'req_50': r50,
                    'base_95': ec_r * K95, 'base_50': ec_r * K50,
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels(f'{lbl} 95%', r95, ce_curr, False, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels(f'{lbl} 50%', r50, ce_curr, False, iso_v, farmaco),
                    'xlabel': 'Ce Remifentanilo (ng/ml)', 'unit': 'ng/ml'
                })

            # --- PROPOFOL + KETAMINA (5) ---
            elif 'Shen 2026' in iso_v:
                r95 = keep_nan(FM.shen_2026_prop_principal_iso_ket(ce_curr, 0.95))
                r50 = keep_nan(FM.shen_2026_prop_principal_iso_ket(ce_curr, 0.50))
                res.update({
                    'x95': FM.shen_2026_prop_principal_iso_ket(ce_y, 0.95),
                    'x50': FM.shen_2026_prop_principal_iso_ket(ce_y, 0.50),
                    'req_95': r95, 'req_50': r50,
                    'base_95': np.nan, 'base_50': np.nan,
                    'lbl_95': 'No Movimiento 95%', 'lbl_50': 'No Movimiento 50%',
                    'req_lbl_95': 'Req No Mov. 95%', 'req_lbl_50': 'Req No Mov. 50%',
                    'xlabel': 'Ce Ketamina (ng/ml)', 'unit': 'ng/ml'
                })

            elif 'Hui 1995' in iso_v:
                ef_str = 'Tolerancia al Estímulo Eléctrico' if 'Eléctrico' in iso_v else 'LOC'
                lbl = 'Tol. Eléctrica' if 'Eléctrico' in iso_v else 'LOC'
                r95 = keep_nan(FM.hui_1995_prop_principal_iso_ket(ce_curr, 0.95, ef_str))
                r50 = keep_nan(FM.hui_1995_prop_principal_iso_ket(ce_curr, 0.50, ef_str))
                res.update({
                    'x95': FM.hui_1995_prop_principal_iso_ket(ce_y, 0.95, ef_str),
                    'x50': FM.hui_1995_prop_principal_iso_ket(ce_y, 0.50, ef_str),
                    'req_95': r95, 'req_50': r50,
                    'base_95': FM.hui_1995_prop_principal_iso_ket(0.0, 0.95, ef_str),
                    'base_50': FM.hui_1995_prop_principal_iso_ket(0.0, 0.50, ef_str),
                    'lbl_95': f'{lbl} 95%', 'lbl_50': f'{lbl} 50%',
                    'req_lbl_95': f'Req {lbl} 95%', 'req_lbl_50': f'Req {lbl} 50%',
                    'xlabel': 'Ce Ketamina (ng/ml)', 'unit': 'ng/ml'
                })

            elif 'Coulter 2014' in iso_v:
                efecto_str = 'Electrico' if ('Electrico' in iso_v or 'Eléctrico' in iso_v) else 'CHWSS'
                lbl = 'Tol. Eléctrica' if efecto_str == 'Electrico' else 'Sedación'
                r95 = keep_nan(FM.coulter_2014_prop_principal_iso_ket(ce_curr, 0.95, efecto_str))
                r50 = keep_nan(FM.coulter_2014_prop_principal_iso_ket(ce_curr, 0.50, efecto_str))
                res.update({
                    'x95': FM.coulter_2014_prop_principal_iso_ket(ce_y, 0.95, efecto_str),
                    'x50': FM.coulter_2014_prop_principal_iso_ket(ce_y, 0.50, efecto_str),
                    'req_95': r95, 'req_50': r50,
                    'base_95': FM.coulter_2014_prop_principal_iso_ket(0.0, 0.95, efecto_str),
                    'base_50': FM.coulter_2014_prop_principal_iso_ket(0.0, 0.50, efecto_str),
                    'lbl_95': f'{lbl} 95%', 'lbl_50': f'{lbl} 50%',
                    'req_lbl_95': f'Req {lbl} 95%', 'req_lbl_50': f'Req {lbl} 50%',
                    'xlabel': 'Ce Ketamina (ng/ml)', 'unit': 'ng/ml'
                })

        elif farmaco == 'Sevoflurano':
            low = iso_v.lower()

            if 'Katoh' in iso_v:
                ef_str = 'LOC 1998' if 'LOC' in iso_v else ('Somática 1998' if '1998' in iso_v else ('Somática 1999' if 'Movimiento' in iso_v else 'Simpática 1999'))
                lbl = 'LOC' if 'LOC' in iso_v else ('No Mov.' if 'Somática' in ef_str else 'Simpática')
                r95 = keep_nan(FM.katoh_sevo_principal_iso_fent(ce_curr, 0.95, ef_str))
                r50 = keep_nan(FM.katoh_sevo_principal_iso_fent(ce_curr, 0.50, ef_str))
                res.update({
                    'x95': FM.katoh_sevo_principal_iso_fent(ce_y, 0.95, ef_str),
                    'x50': FM.katoh_sevo_principal_iso_fent(ce_y, 0.50, ef_str),
                    'req_95': r95, 'req_50': r50,
                    'base_95': np.nan, 'base_50': np.nan,
                    'lbl_95': f'{lbl} 95%', 'lbl_50': f'{lbl} 50%',
                    'req_lbl_95': f'Req {lbl} 95%', 'req_lbl_50': f'Req {lbl} 50%',
                    'xlabel': 'Ce Fentanilo (ng/ml)', 'unit': 'ng/ml'
                })

            elif 'Vereecke 2013' in iso_v:
                is_mov = 'Movimiento' in iso_v
                c50_f, c50_s, gamma, gamma_o = (2.07, 1.73, 6.40, 0.931) if is_mov else (0.43, 4.60, 6.40, 0.931)
                lbl = 'No Mov.' if is_mov else 'No ↑ PAS'
                r95 = keep_nan(FM.vereecke_sevo_principal_iso_fent(ce_curr, c50_s, c50_f, gamma_o, gamma, 0.95))
                r50 = keep_nan(FM.vereecke_sevo_principal_iso_fent(ce_curr, c50_s, c50_f, gamma_o, gamma, 0.50))
                res.update({
                    'x95': FM.vereecke_sevo_principal_iso_fent(ce_y, c50_s, c50_f, gamma_o, gamma, 0.95),
                    'x50': FM.vereecke_sevo_principal_iso_fent(ce_y, c50_s, c50_f, gamma_o, gamma, 0.50),
                    'req_95': r95, 'req_50': r50,
                    'base_95': np.nan, 'base_50': np.nan,
                    'lbl_95': f'{lbl} 95%', 'lbl_50': f'{lbl} 50%',
                    'req_lbl_95': f'Req {lbl} 95%', 'req_lbl_50': f'Req {lbl} 50%',
                    'xlabel': 'Ce Fentanilo (ng/ml)', 'unit': 'ng/ml'
                })

            elif 'Wang 2026' in iso_v:
                is_prop = 'Propofol' in iso_v
                if is_prop:
                    r95 = keep_nan(FM.wang_2026_sevo_principal_iso_prop(ce_curr, 0.95))
                    r50 = keep_nan(FM.wang_2026_sevo_principal_iso_prop(ce_curr, 0.50))
                    x95 = IsobolasDispatcher._eval_1d_rapido(lambda v: FM.wang_2026_sevo_principal_iso_prop(v, 0.95), ce_y)
                    x50 = IsobolasDispatcher._eval_1d_rapido(lambda v: FM.wang_2026_sevo_principal_iso_prop(v, 0.50), ce_y)
                    b95 = FM.wang_2026_sevo_principal_iso_prop(0.0, 0.95)
                    b50 = FM.wang_2026_sevo_principal_iso_prop(0.0, 0.50)
                    xlabel, unit = 'Ce Propofol (ug/ml)', 'ug/ml'
                else:
                    r95 = keep_nan(FM.wang_2026_sevo_principal_iso_fent(ce_curr, 0.95))
                    r50 = keep_nan(FM.wang_2026_sevo_principal_iso_fent(ce_curr, 0.50))
                    x95 = IsobolasDispatcher._eval_1d_rapido(lambda v: FM.wang_2026_sevo_principal_iso_fent(v, 0.95), ce_y)
                    x50 = IsobolasDispatcher._eval_1d_rapido(lambda v: FM.wang_2026_sevo_principal_iso_fent(v, 0.50), ce_y)
                    b95 = FM.wang_2026_sevo_principal_iso_fent(0.0, 0.95)
                    b50 = FM.wang_2026_sevo_principal_iso_fent(0.0, 0.50)
                    xlabel, unit = 'Ce Fentanilo (ng/ml)', 'ng/ml'
                res.update({
                    'x95': x95, 'x50': x50,
                    'req_95': r95, 'req_50': r50,
                    'base_95': b95, 'base_50': b50,
                    'lbl_95': 'Tol. LMA 95%', 'lbl_50': 'Tol. LMA 50%',
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels('Req Tol. LMA 95%', r95, ce_curr, False, iso_v, farmaco) if is_prop else 'Req Tol. LMA 95%',
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels('Req Tol. LMA 50%', r50, ce_curr, False, iso_v, farmaco) if is_prop else 'Req Tol. LMA 50%',
                    'xlabel': xlabel, 'unit': unit
                })

            elif 'Hannivoort 2016' in iso_v:
                is_prop = 'Propofol' in iso_v
                is_nsri = 'NSRI' in iso_v
                if is_prop:
                    r95 = keep_nan(FM.hannivoort_2016_sevo_principal_iso_prop(ce_curr, 0.95))
                    r50 = keep_nan(FM.hannivoort_2016_sevo_principal_iso_prop(ce_curr, 0.50))
                    x95 = FM.hannivoort_2016_sevo_principal_iso_prop(ce_y, 0.95)
                    x50 = FM.hannivoort_2016_sevo_principal_iso_prop(ce_y, 0.50)
                    b95 = FM.hannivoort_2016_sevo_principal_iso_prop(0.0, 0.95)
                    b50 = FM.hannivoort_2016_sevo_principal_iso_prop(0.0, 0.50)
                    xlabel, unit = 'Ce Propofol (ug/ml)', 'ug/ml'
                else:
                    r95 = keep_nan(FM.hannivoort_2016_sevo_principal_iso_remi(ce_curr, 0.95))
                    r50 = keep_nan(FM.hannivoort_2016_sevo_principal_iso_remi(ce_curr, 0.50))
                    x95 = FM.hannivoort_2016_sevo_principal_iso_remi(ce_y, 0.95)
                    x50 = FM.hannivoort_2016_sevo_principal_iso_remi(ce_y, 0.50)
                    b95, b50 = np.nan, np.nan
                    xlabel, unit = 'Ce Remifentanilo (ng/ml)', 'ng/ml'

                lbl95 = 'Target NSRI 13.5' if is_nsri else 'PTOL 95%'
                lbl50 = 'Target NSRI 50' if is_nsri else 'PTOL 50%'
                rl95 = IsobolasDispatcher.format_eeg_labels(f'Req {lbl95}', r95, ce_curr, False, iso_v, farmaco)
                rl50 = IsobolasDispatcher.format_eeg_labels(f'Req {lbl50}', r50, ce_curr, False, iso_v, farmaco)
                res.update({
                    'x95': x95, 'x50': x50,
                    'req_95': r95, 'req_50': r50,
                    'base_95': b95, 'base_50': b50,
                    'lbl_95': lbl95, 'lbl_50': lbl50,
                    'req_lbl_95': rl95, 'req_lbl_50': rl50,
                    'xlabel': xlabel, 'unit': unit
                })

            elif 'Manyam 2006' in iso_v:
                if '≤ 1' in iso_v: b0, b1, b2, b3, lbl = 7.30, 7.84, 0.23, 3.94, 'MOAA/S ≤ 1'
                elif '≥ 4' in iso_v: b0, b1, b2, b3, lbl = 4.19, 4.25, 0.28, 0.58, 'MOAA/S ≥ 4'
                elif 'mecán' in low or 'mecan' in low: b0, b1, b2, b3, lbl = 3.82, 2.43, 0.54, 1.27, 'Tol. Mecánico'
                elif 'térm' in low or 'term' in low: b0, b1, b2, b3, lbl = 3.38, 1.32, 0.55, 3.47, 'Tol. Térmico'
                elif 'eléctr' in low or 'electr' in low: b0, b1, b2, b3, lbl = 3.27, 0.97, 0.088, 1.09, 'Tol. Eléctrico'
                else: b0, b1, b2, b3, lbl = 3.70, 2.36, 0.54, 1.22, 'Laringoscopia'

                r95 = keep_nan(FM.manyam_sevo_principal_iso_remi(ce_curr, b0, b1, b2, b3, 0.95))
                r50 = keep_nan(FM.manyam_sevo_principal_iso_remi(ce_curr, b0, b1, b2, b3, 0.50))
                res.update({
                    'x95': FM.manyam_sevo_principal_iso_remi(ce_y, b0, b1, b2, b3, 0.95),
                    'x50': FM.manyam_sevo_principal_iso_remi(ce_y, b0, b1, b2, b3, 0.50),
                    'req_95': r95, 'req_50': r50,
                    'base_95': FM.manyam_sevo_principal_iso_remi(0.0, b0, b1, b2, b3, 0.95),
                    'base_50': FM.manyam_sevo_principal_iso_remi(0.0, b0, b1, b2, b3, 0.50),
                    'lbl_95': f'{lbl} 95%', 'lbl_50': f'{lbl} 50%',
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels(f'Req {lbl} 95%', r95, ce_curr, False, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels(f'Req {lbl} 50%', r50, ce_curr, False, iso_v, farmaco),
                    'xlabel': 'Ce Remifentanilo (ng/ml)', 'unit': 'ng/ml'
                })

            elif 'Manyam 2007' in iso_v and 'BIS' in iso_v:
                r40 = keep_nan(FM.manyam_2007_sevo_principal_bis_iso_remi(ce_curr, 40.0))
                r60 = keep_nan(FM.manyam_2007_sevo_principal_bis_iso_remi(ce_curr, 60.0))
                res.update({
                    'x95': FM.manyam_2007_sevo_principal_bis_iso_remi(ce_y, 40.0),
                    'x50': FM.manyam_2007_sevo_principal_bis_iso_remi(ce_y, 60.0),
                    'req_95': r40, 'req_50': r60,
                    'base_95': FM.manyam_2007_sevo_principal_bis_iso_remi(0.0, 40.0),
                    'base_50': FM.manyam_2007_sevo_principal_bis_iso_remi(0.0, 60.0),
                    'lbl_95': 'Target BIS 40', 'lbl_50': 'Target BIS 60',
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels('Req Target BIS 40', r40, ce_curr, False, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels('Req Target BIS 60', r60, ce_curr, False, iso_v, farmaco),
                    'xlabel': 'Ce Remifentanilo (ng/ml)', 'unit': 'ng/ml'
                })

            elif 'Johnson' in iso_v:
                is_waking = '≥ 2' in iso_v
                if 'mecán' in low or 'mecan' in low: ec_s, ec_r, alp, n, lbl = 0.89, 1.2, 0.8, 3.1, 'Tol. Mecánico'
                elif is_waking: ec_s, ec_r, alp, n, lbl = 0.78, 50.2, 12.4, 4.4, 'MOAA/S ≥ 2'
                else: ec_s, ec_r, alp, n, lbl = 0.78, 50.2, 12.4, 4.4, 'MOAA/S ≤ 1'

                r95 = keep_nan(FM.greco_sevo_principal_iso_co(ce_curr, ec_r, ec_s, alp, n, 0.95, is_waking))
                r50 = keep_nan(FM.greco_sevo_principal_iso_co(ce_curr, ec_r, ec_s, alp, n, 0.50, is_waking))
                res.update({
                    'x95': FM.greco_sevo_principal_iso_co(ce_y, ec_r, ec_s, alp, n, 0.95, is_waking),
                    'x50': FM.greco_sevo_principal_iso_co(ce_y, ec_r, ec_s, alp, n, 0.50, is_waking),
                    'req_95': r95, 'req_50': r50,
                    'base_95': FM.greco_sevo_principal_iso_co(0.0, ec_r, ec_s, alp, n, 0.95, is_waking),
                    'base_50': FM.greco_sevo_principal_iso_co(0.0, ec_r, ec_s, alp, n, 0.50, is_waking),
                    'lbl_95': f'{lbl} 95%', 'lbl_50': f'{lbl} 50%',
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels(f'Req {lbl} 95%', r95, ce_curr, False, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels(f'Req {lbl} 50%', r50, ce_curr, False, iso_v, farmaco),
                    'xlabel': 'Ce Remifentanilo (ng/ml)', 'unit': 'ng/ml'
                })

            elif 'Heyse 2014' in iso_v:
                if 'BIS' in iso_v: e0, gamma, c50_r, c50_s, lbl = 89.5, 1.88, 27.3, (2.29 if 'post' in iso_v else 1.99), 'BIS'
                elif 'SE ' in iso_v: e0, gamma, c50_r, c50_s, lbl = 97.1, 1.87, 16.2, (2.13 if 'post' in iso_v else 1.82), 'SE'
                else: e0, gamma, c50_r, c50_s, lbl = 103.0, 2.08, 18.2, (2.24 if 'post' in iso_v else 1.88), 'RE'
                r40 = keep_nan(FM.heyse_2014_sevo_principal_iso_remi(ce_curr, 40.0, e0, c50_s, c50_r, gamma))
                r60 = keep_nan(FM.heyse_2014_sevo_principal_iso_remi(ce_curr, 60.0, e0, c50_s, c50_r, gamma))
                res.update({
                    'x95': FM.heyse_2014_sevo_principal_iso_remi(ce_y, 40.0, e0, c50_s, c50_r, gamma),
                    'x50': FM.heyse_2014_sevo_principal_iso_remi(ce_y, 60.0, e0, c50_s, c50_r, gamma),
                    'req_95': r40, 'req_50': r60,
                    'base_95': FM.heyse_2014_sevo_principal_iso_remi(0.0, 40.0, e0, c50_s, c50_r, gamma),
                    'base_50': FM.heyse_2014_sevo_principal_iso_remi(0.0, 60.0, e0, c50_s, c50_r, gamma),
                    'lbl_95': f'Target {lbl} 40', 'lbl_50': f'Target {lbl} 60',
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels(f'Req {lbl} 40', r40, ce_curr, False, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels(f'Req {lbl} 60', r60, ce_curr, False, iso_v, farmaco),
                    'xlabel': 'Ce Remifentanilo (ng/ml)', 'unit': 'ng/ml'
                })

            elif 'Kuizenga 2019' in iso_v:
                r25 = keep_nan(FM.kuizenga_2019_sevo_principal_iso_remi(ce_curr, 25.0))
                r50 = keep_nan(FM.kuizenga_2019_sevo_principal_iso_remi(ce_curr, 50.0))
                res.update({
                    'x95': FM.kuizenga_2019_sevo_principal_iso_remi(ce_y, 25.0),
                    'x50': FM.kuizenga_2019_sevo_principal_iso_remi(ce_y, 50.0),
                    'req_95': r25, 'req_50': r50,
                    'base_95': np.nan, 'base_50': np.nan,
                    'lbl_95': 'Target PSI 25', 'lbl_50': 'Target PSI 50',
                    'req_lbl_95': IsobolasDispatcher.format_eeg_labels('Req Target PSI 25', r25, ce_curr, False, iso_v, farmaco),
                    'req_lbl_50': IsobolasDispatcher.format_eeg_labels('Req Target PSI 50', r50, ce_curr, False, iso_v, farmaco),
                    'xlabel': 'Ce Remifentanilo (ng/ml)', 'unit': 'ng/ml'
                })

        return res


def evaluar_modelo_pd(nombre_pd: str, farmaco: str, ce, cp, edad):
    """
    Fuente única de verdad para evaluar cualquier modelo PD (1D o N-D), incluyendo:
    - Todos los modelos PD directos (monoterapia) de Fentanilo, Remifentanilo, Ketamina, Propofol y Sevoflurano.
    Acepta `edad` escalar o array numpy de la misma forma que `ce`.
    """
    FM = FarmacoMatematica
    ce_s = np.maximum(0.0, np.asarray(ce, dtype=float))
    cp_s = np.maximum(0.0, np.asarray(cp, dtype=float))
    nm = nombre_pd[4:] if isinstance(nombre_pd, str) and nombre_pd.startswith('PD: ') else nombre_pd

    # --- 1. Modelos PD directos (Fentanilo, Remifentanilo, Propofol) ---
    if nm == 'SEF (Scott 1985)':
        return FM.hill(ce_s, 6.9, 4.9, 19.2, 5.1)
    if nm in ('SEF (Scott 1987)', 'SEF (Scott 1987 / Edad)'):
        return FM.hill(ce_s, np.maximum(0.1, 11.4 - 0.0675 * edad), 4.3, 18.9, 5.9)
    if nm == 'SEF (Scott 1991)':
        return FM.hill(ce_s, 8.1, 6.2, 25.0, 8.2)
    if nm == 'Probabilidad de VAS < 5 al aplicar 20 N (Bae 2020)':
        return FM.hill(ce_s, 0.63, 2.24, 0.0, 100.0)
    if nm == 'Poder Theta (Balanza 2022)':
        return (ce_s - 5.5) / 0.55
    if nm == 'IVM (Balanza 2022)':
        return np.clip(-1.62 * ((ce_s - 5.5) / 0.55) + 83.8, 0.0, 100.0)
    if nm in ('LOC (Balanza 2022)', 'Pérdida Conciencia (Balanza 2022)'):
        return 100.0 / (1.0 + np.exp(np.clip(-(2.6 - 0.1508 * ((ce_s - 5.5) / 0.55)), -50.0, 50.0)))
    if nm == 'Depresión VM (%) (Mildh 2001)':
        return 100.0 * (ce_s / (5.49 + ce_s))
    if nm == 'VM (Mildh 2001)':
        return 9.9 * (1.0 - (ce_s / (5.49 + ce_s)))
    if nm == 'FR (Mildh 2001)':
        return 15.1 * (1.0 - (ce_s / (3.15 + ce_s)))
    if nm == 'PaCO2 (Mildh 2001)':
        return 40.503 + (3.915 * ce_s)
    if nm in ('SEF (Minto 1997)', 'SEF (Minto 1997 / Edad)'):
        return FM.hill(ce_s, np.maximum(0.1, 13.1 - 0.148 * (edad - 40.0)), 2.44, 20.0, 5.5)
    if nm == 'SEF (Egan 1996)':
        return FM.hill(ce_s, 19.9, 4.3, 19.0, 5.2)
    if nm == 'SEF (Eleveld 2017)':
        return FM.hill(ce_s, 12.7, 2.87, 19.9, 5.66)
    if nm == 'Factor de Tolerancia al Estimulo Mecanico (Abad 2022)':
        return FM.hill(ce_s, 2.8, 1.9, 1.0, 3.88)
    if nm == 'Indice NoL con Sevoflurano CAM 1 (Cruzat 2024)':
        return FM.cruzat_2024_nol(ce_s)
    if nm == 'Nivel de Sedación CHWSS (Herd 2008)':
        return FM.herd_2008_sedacion(ce_s)
    if nm == 'Probabilidad de llegar al despertar (Herd 2008)':
        return FM.herd_2008_prob_despertar(ce_s)
    if nm in ('Probabilidad LOC ajustada por Edad (Schnider 1999)', 'Probabilidad LOC (Schnider 1999 / Edad)'):
        return FM.schnider_1999_loc_prob(ce_s, edad, as_percent=True)
    if nm in ('EEG Bifásico CUP ajustado por Edad (Schnider 1999)', 'EEG Bifásico CUP (Schnider 1999 / Edad)'):
        return FM.schnider_1999_cup_eeg(ce_s, edad)
    if nm == 'Supresión Índice AEP (%) (White 1999)':
        return FM.white_1999_aep_supresion(ce_s, as_percent=True)
    if nm == 'Probabilidad de Despertar Temprano (White 1999)':
        return FM.white_1999_prob_despertar(ce_s, as_percent=True)
    if nm == 'BIS (Coppens 2011)':
        return FM.coppens_2011_bis(ce_s, 'Coppens')
    if nm == 'BIS (Coppens-Kataria 2011)':
        return FM.coppens_2011_bis(ce_s, 'Kataria')
    if nm == 'BIS (Coppens-Absalom 2011)':
        return FM.coppens_2011_bis(ce_s, 'Absalom')
    if nm == 'BIS (Coppens-Schuttler 2011)':
        return FM.coppens_2011_bis(ce_s, 'Schuttler')
    if nm in ('BIS (Eleveld 2018)', 'BIS con delay (Eleveld 2018)', 'BIS (Eleveld 2018 / Edad)', 'BIS con delay (Eleveld 2018 / Edad)'):
        return FM.eleveld_2018_bis(ce_s, edad)

    # --- 2. Inhalatorios monoterapia (evaluados sobre Ce = ce_s) ---
    if nm == 'BIS (Olofsen 1999)':
        return FM.olofsen_1999_eeg(ce_s, farmaco, 'BIS')
    if nm == 'SEF (Olofsen 1999)':
        return FM.olofsen_1999_eeg(ce_s, farmaco, 'SEF')
    if nm == 'SEF95 (Rehberg 1999)':
        return FM.rehberg_1999_sef95(ce_s, farmaco)
    if nm in ('BIS (Kreuer 2009 / Edad)', 'BIS (Kreuer 2009)'):
        return FM.kreuer_2009_eeg(ce_s, edad, farmaco, 'BIS')
    if nm in ('Narcotrend (Kreuer 2009 / Edad)', 'Narcotrend (Kreuer 2009)'):
        return FM.kreuer_2009_eeg(ce_s, edad, farmaco, 'NCT')

    # --- 3. Propofol y Sevoflurano monoterapia (Kuizenga et al. 2019 — Tablas 2 y 3, sobre Ce) ---
    if nm == 'PSI-2 (Kuizenga 2019)':
        return FM.kuizenga_2019_prob(ce_s, farmaco, 'PSI', 0.0)
    if nm == 'Pérdida de la Conciencia (Kuizenga 2019)':
        return FM.kuizenga_2019_nrcn_prob(ce_s, farmaco, as_percent=True)
    if nm == 'Probabilidad de Tolerar el Estímulo Eléctrico (Kuizenga 2019)':
        return FM.kuizenga_2019_tots_prob(ce_s, farmaco, as_percent=True)

    # Fallback: modelos directos de Ketamina
    usa_cp = ('Abuhelwa' in nm or 'Schüttler 1987' in nm)
    res_k = FM.ketamina_pd(cp_s if usa_cp else ce_s, nm)
    return res_k if isinstance(res_k, np.ndarray) else np.full_like(ce_s, np.nan)


def calcular_superficie_3d_1f(
    farmaco: str,
    modelo_3d: str,
    edad: float,
    base_max: float,
    iso_50: list,
    iso_95: list,
    ce_y_clasico: np.ndarray,
    res: int = 25
) -> Dict[str, Any]:
    """Calcula la malla 3D (x_mesh, y_mesh, z_mesh) para cualquier modelo 3D de los 5 fármacos."""
    FM = FarmacoMatematica
    ep = str(modelo_3d or '')
    is_prop = 'Propofol' in ep
    is_sevo = 'Sevoflurano' in ep
    is_fent = 'Fentanilo' in ep
    is_remi = 'Remifentanilo' in ep
    is_ket  = 'Ketamina' in ep

    if farmaco == 'Fentanilo':
        y_max = 10.0
        if 'Jeleazcov 2008' in ep and is_remi:
            x_max, xlab = 35.0, 'Ce Remifentanilo (ng/ml)'
        elif any(k in ep for k in ('Jeleazcov 2008', 'Wiczling 2016', 'Bienert 2020')):
            x_max, xlab = 15.0, 'Ce Propofol (ug/ml)'
        elif is_prop:
            x_max, xlab = 30.0, 'Ce Propofol (ug/ml)'
        else:
            x_max, xlab = 8.0, 'etSEV (%)'
        ylab = 'Ce Fentanilo (ng/ml)'
    elif farmaco == 'Remifentanilo':
        if 'Jonkman' in ep:
            y_max, x_max, xlab = max(base_max, 10.0), 1000.0, 'Ce Ketamina (ng/ml)'
        elif 'Jeleazcov 2008' in ep and is_fent:
            y_max, x_max, xlab = 35.0, 15.0, 'Ce Fentanilo (ng/ml)'
        else:
            y_max = max(base_max, 10.0)
            x_max = 15.0 if is_prop else 8.0
            xlab = 'Ce Propofol (ug/ml)' if is_prop else 'etSEV (%)'
        ylab = 'Ce Remifentanilo (ng/ml)'
    elif farmaco == 'Ketamina':
        y_max = max(base_max, 1000.0)
        if 'Jonkman' in ep:
            x_max, xlab = 10.0, 'Ce Remifentanilo (ng/ml)'
        elif is_prop:
            x_max, xlab = 15.0, 'Ce Propofol (ug/ml)'
        else:
            x_max, xlab = 8.0, 'etSEV (%)'
        ylab = 'Ce Ketamina (ng/ml)'
    elif farmaco == 'Propofol':
        y_max = max(base_max, 15.0)
        if is_ket:
            x_max, xlab = 1000.0, 'Ce Ketamina (ng/ml)'
        elif is_sevo:
            x_max, xlab = 8.0, 'etSEV (%)'
        elif is_fent:
            x_max, xlab = 10.0, 'Ce Fentanilo (ng/ml)'
        else:
            x_max, xlab = 15.0, 'Ce Remifentanilo (ng/ml)'
        ylab = 'Ce Propofol (ug/ml)'
    else:  # Sevoflurano
        y_max = max(base_max, 6.0)
        if is_prop:
            x_max, xlab = 15.0, 'Ce Propofol (ug/ml)'
        elif is_fent:
            x_max, xlab = 10.0, 'Ce Fentanilo (ng/ml)'
        else:
            x_max, xlab = 15.0, 'Ce Remifentanilo (ng/ml)'
        ylab = 'etSEV (%)'

    x_m = np.linspace(0.0, x_max, res)
    y_m = np.linspace(0.0, y_max, res)
    X, Y = np.meshgrid(x_m, y_m)
    Z = np.zeros_like(X)

    eff_kazama = {
        '↓ FC 15%': 'Disminución FC 15%', '↓ FC 30%': 'Disminución FC 30%',
        'No Movimiento': 'Respuesta Somática', 'No ↑ PAS 15%': 'Supresión Aumento PAS 15%',
        '↓ PAS 15%': 'Disminución PAS 15%', '↓ PAS 30%': 'Disminución PAS 30%',
        '↓ PAS 40%': 'Disminución PAS 40%'
    }

    if farmaco == 'Fentanilo':
        if 'Smith 1994' in ep:
            if 'LOC' in ep:
                b50 = max(1.0, 4.9 - 0.09 * (edad - 20.0)); b95 = b50 * (5.4 / 3.3); fr = (0.50 * Y) / (0.75 + Y)
            else:
                b50, b95 = 15.2, 27.4; fr = (0.95 * Y**1.4) / (0.63**1.4 + Y**1.4)
            u50 = np.clip(b50 * (1.0 - fr), 1e-5, None)
            rat = np.clip((b95 * (1.0 - fr)) / u50, 1.01, None)
            gm = np.log(19.0) / np.log(rat)
            Z = (X**gm) / (X**gm + u50**gm) * 100.0
        elif 'Kazama 1998' in ep:
            ef = next((v for k, v in eff_kazama.items() if k in ep), 'Respuesta Somática')
            Z = FM.kazama_1998_prob(X, Y, ef, True)
        elif 'Katoh' in ep:
            ef = 'LOC 1998' if 'LOC' in ep else ('Somática 1998' if '1998' in ep else ('Somática 1999' if 'Movimiento' in ep else 'Simpática 1999'))
            Z = FM.katoh_prob(X, Y, ef, True)
        elif 'Vereecke 2013' in ep:
            is_m = 'Movimiento' in ep
            Z = FM.vereecke_prob(X, Y, 1.73 if is_m else 4.60, 2.07 if is_m else 0.43, 0.931, 6.40, True)
        elif 'Wang 2026' in ep:
            Z = FM.wang_2026_prob(X, Y, 9.77 if is_prop else 4.29, True)
        elif 'Jeleazcov 2008' in ep:
            Z = FM.jeleazcov_2008_bis(0.0, X, Y) if is_remi else FM.jeleazcov_2008_bis(X, 0.0, Y)
        elif 'Wiczling 2016' in ep:
            Z = FM.wiczling_2016_bis(X, Y)
        elif 'Bienert 2020' in ep:
            Z = FM.bienert_2020_bis(X, Y)
    elif farmaco == 'Remifentanilo':
        if 'Bouillon 2004' in ep:
            Z = FM.bouillon_2004_bis(X, Y) if 'BIS' in ep else FM.bouillon_2004_prob(X, Y, 'LOC' if 'LOC' in ep else 'Laringoscopia', True)
        elif 'Jeleazcov 2008' in ep:
            Z = FM.jeleazcov_2008_bis(0.0, Y, X) if is_fent else FM.jeleazcov_2008_bis(X, Y, 0.0)
        elif 'Kuizenga 2019' in ep:
            Z = FM.kuizenga_2019_prob(X, 'Propofol' if is_prop else 'Sevoflurano', 'PSI', Y)
        elif 'Jonkman' in ep:
            Z = FM.jonkman_remi_principal_prob(X, Y, True)
        elif 'Heyse 2014' in ep:
            if 'BIS' in ep: e0, gm, c50r, c50s = 89.5, 1.88, 27.3, (2.29 if 'post' in ep else 1.99)
            elif 'SE ' in ep: e0, gm, c50r, c50s = 97.1, 1.87, 16.2, (2.13 if 'post' in ep else 1.82)
            else: e0, gm, c50r, c50s = 103.0, 2.08, 18.2, (2.24 if 'post' in ep else 1.88)
            Z = FM.heyse_2014_prob(X, Y, e0, c50s, c50r, gm)
        elif 'Johnson 2010' in ep:
            if 'mecan' in ep.lower() or 'mecán' in ep.lower(): ec_s, ec_r, al, n, inv = 0.89, 1.2, 0.8, 3.1, False
            else: ec_s, ec_r, al, n, inv = 0.78, 50.2, 12.4, 4.4, ('≥ 2' in ep)
            Z = FM.greco_prob(X, Y, ec_s, ec_r, al, n, invert=inv, as_percent=True)
        elif 'Johnson 2008' in ep:
            ec_p, ec_r, al, n, inv = (1.3, 10.5, 2.8, 3.5, True) if '≥ 2' in ep else (2.2, 33.1, 3.6, 5.0, False)
            Z = FM.greco_prob(X, Y, ec_p, ec_r, al, n, invert=inv, as_percent=True)
        elif 'Kern 2004' in ep:
            if 'Electrico' in ep or 'Eléctrico' in ep: ec_p, ec_r, al, n, inv = 4.56, 21.3, 14.7, 6.0, False
            elif 'Mecanico' in ep or 'Mecánico' in ep: ec_p, ec_r, al, n, inv = 4.16, 8.84, 8.2, 8.3, False
            elif 'Laringoscopia' in ep: ec_p, ec_r, al, n, inv = 5.60, 48.9, 33.2, 2.2, False
            else: ec_p, ec_r, al, n, inv = 1.8, 12.5, 5.1, 5.8, ('≥ 4' in ep)
            Z = FM.greco_prob(X, Y, ec_p, ec_r, al, n, invert=inv, as_percent=True)
        elif 'Manyam 2007' in ep:
            Z = FM.greco_prob(X, Y, 2.37, 38.02, 0.52, 1.12, invert=True, as_percent=True)
        elif 'Manyam 2006' in ep:
            low = ep.lower()
            if '≤ 1' in ep: b0, b1, b2, b3 = 7.30, 7.84, 0.23, 3.94
            elif '≥ 4' in ep: b0, b1, b2, b3 = 4.19, 4.25, 0.28, 0.58
            elif 'mecan' in low or 'mecán' in low: b0, b1, b2, b3 = 3.82, 2.43, 0.54, 1.27
            elif 'term' in low or 'térm' in low: b0, b1, b2, b3 = 3.38, 1.32, 0.55, 3.47
            elif 'electr' in low or 'eléctr' in low: b0, b1, b2, b3 = 3.27, 0.97, 0.088, 1.09
            else: b0, b1, b2, b3 = 3.70, 2.36, 0.54, 1.22
            Z = FM.manyam_prob(X, Y, b0, b1, b2, b3, True)
    elif farmaco == 'Ketamina':
        if 'Jonkman' in ep:
            Z = FM.jonkman_keta_principal_prob(X, Y, True)
        elif 'Hui' in ep:
            Z = FM.hui_1995_prob(X, Y, 'Tolerancia al Estímulo Eléctrico' if 'Eléctrico' in ep else 'LOC', True)
        elif 'Shen' in ep:
            Z = FM.shen_2026_prob(X, Y, True)
        elif 'Coulter' in ep:
            Z = FM.coulter_2014_prob(X, Y, 'Electrico' if 'Electrico' in ep else 'CHWSS', True)
    elif farmaco == 'Propofol':
        if 'Smith 1994' in ep:
            Z = FM.smith_1994_prop_principal_prob(X, Y, edad, 'LOC' if 'LOC' in ep else 'No Movimiento', True)
        elif 'Kazama 1998' in ep:
            ef = next((v for k, v in eff_kazama.items() if k in ep), 'Respuesta Somática')
            Z = FM.kazama_1998_prop_principal_prob(X, Y, ef, True)
        elif 'Wang 2026' in ep:
            Z = FM.wang_2026_prop_principal_sevo_prob(X, Y, True) if is_sevo else FM.wang_2026_prop_principal_prob(X, Y, True)
        elif 'Jeleazcov 2008' in ep:
            Z = FM.jeleazcov_2008_prop_principal_bis(X, Y, 'Remifentanilo' if is_remi else 'Fentanilo')
        elif 'Wiczling 2016' in ep:
            Z = FM.wiczling_2016_prop_principal_bis(X, Y)
        elif 'Bienert 2020' in ep:
            Z = FM.bienert_2020_prop_principal_bis(X, Y)
        elif 'Bouillon 2004' in ep:
            Z = FM.bouillon_2004_prop_principal_bis(X, Y) if 'BIS' in ep else FM.bouillon_2004_prop_principal_prob(X, Y, 'LOC' if 'LOC' in ep else 'Laringoscopia', True)
        elif 'Kuizenga 2019' in ep:
            Z = FM.kuizenga_2019_prop_principal_prob(X, Y)
        elif 'Johnson 2008' in ep:
            ec_p, ec_r, al, n, inv = (1.3, 10.5, 2.8, 3.5, True) if '≥ 2' in ep else (2.2, 33.1, 3.6, 5.0, False)
            Z = FM.greco_prop_principal_prob(X, Y, ec_r, ec_p, al, n, invert=inv, as_percent=True)
        elif 'Kern 2004' in ep:
            if 'Electrico' in ep or 'Eléctrico' in ep: ec_p, ec_r, al, n, inv = 4.56, 21.3, 14.7, 6.0, False
            elif 'Mecanico' in ep or 'Mecánico' in ep: ec_p, ec_r, al, n, inv = 4.16, 8.84, 8.2, 8.3, False
            elif 'Laringoscopia' in ep: ec_p, ec_r, al, n, inv = 5.60, 48.9, 33.2, 2.2, False
            else: ec_p, ec_r, al, n, inv = 1.8, 12.5, 5.1, 5.8, ('≥ 4' in ep)
            Z = FM.greco_prop_principal_prob(X, Y, ec_r, ec_p, al, n, invert=inv, as_percent=True)
        elif 'Shen 2026' in ep:
            Z = FM.shen_2026_prop_principal_prob(X, Y, True)
        elif 'Hui 1995' in ep:
            Z = FM.hui_1995_prop_principal_prob(X, Y, 'Tolerancia al Estímulo Eléctrico' if 'Eléctrico' in ep else 'LOC', True)
        elif 'Coulter 2014' in ep:
            Z = FM.coulter_2014_prop_principal_prob(X, Y, 'Electrico' if 'Electrico' in ep else 'CHWSS', True)
    else:  # Sevoflurano
        if 'Katoh' in ep:
            ef = 'LOC 1998' if 'LOC' in ep else ('Somática 1998' if '1998' in ep else ('Somática 1999' if 'Movimiento' in ep else 'Simpática 1999'))
            Z = FM.katoh_sevo_principal_prob(X, Y, ef, True)
        elif 'Vereecke 2013' in ep:
            is_m = 'Movimiento' in ep
            Z = FM.vereecke_sevo_principal_prob(X, Y, 1.73 if is_m else 4.60, 2.07 if is_m else 0.43, 0.931, 6.40, True)
        elif 'Wang 2026' in ep:
            Z = FM.wang_2026_sevo_principal_prop_prob(X, Y, True) if is_prop else FM.wang_2026_sevo_principal_fent_prob(X, Y, True)
        elif 'Hannivoort 2016' in ep:
            if is_prop:
                Z = FM.hannivoort_2016_sevo_principal_prop_nsri(X, Y) if 'NSRI' in ep else FM.hannivoort_2016_sevo_principal_prop_ptol(X, Y, True)
            else:
                Z = FM.hannivoort_2016_sevo_principal_remi_nsri(X, Y) if 'NSRI' in ep else FM.hannivoort_2016_sevo_principal_remi_ptol(X, Y, True)
        elif 'Manyam 2007' in ep:
            Z = FM.manyam_2007_sevo_principal_bis(X, Y)
        elif 'Manyam 2006' in ep:
            low = ep.lower()
            if '≤ 1' in ep: b0, b1, b2, b3 = 7.30, 7.84, 0.23, 3.94
            elif '≥ 4' in ep: b0, b1, b2, b3 = 4.19, 4.25, 0.28, 0.58
            elif 'mecan' in low or 'mecán' in low: b0, b1, b2, b3 = 3.82, 2.43, 0.54, 1.27
            elif 'term' in low or 'térm' in low: b0, b1, b2, b3 = 3.38, 1.32, 0.55, 3.47
            elif 'electr' in low or 'eléctr' in low: b0, b1, b2, b3 = 3.27, 0.97, 0.088, 1.09
            else: b0, b1, b2, b3 = 3.70, 2.36, 0.54, 1.22
            Z = FM.manyam_sevo_principal_prob(X, Y, b0, b1, b2, b3, True)
        elif 'Johnson 2010' in ep:
            if 'mecan' in ep.lower() or 'mecán' in ep.lower(): ec_s, ec_r, al, n, inv = 0.89, 1.2, 0.8, 3.1, False
            else: ec_s, ec_r, al, n, inv = 0.78, 50.2, 12.4, 4.4, ('≥ 2' in ep)
            Z = FM.greco_sevo_principal_prob(X, Y, ec_r, ec_s, al, n, invert=inv, as_percent=True)
        elif 'Heyse 2014' in ep:
            if 'BIS' in ep: e0, gm, c50r, c50s = 89.5, 1.88, 27.3, (2.29 if 'post' in ep else 1.99)
            elif 'SE ' in ep: e0, gm, c50r, c50s = 97.1, 1.87, 16.2, (2.13 if 'post' in ep else 1.82)
            else: e0, gm, c50r, c50s = 103.0, 2.08, 18.2, (2.24 if 'post' in ep else 1.88)
            Z = FM.heyse_2014_sevo_principal_prob(X, Y, e0, c50s, c50r, gm)
        elif 'Kuizenga 2019' in ep:
            Z = FM.kuizenga_2019_sevo_principal_prob(X, Y)

    Z = np.nan_to_num(Z, nan=0.0, posinf=100.0, neginf=0.0)
    return {
        "x_mesh": x_m.tolist(),
        "y_mesh": y_m.tolist(),
        "z_mesh": np.round(Z, 2).tolist(),
        "iso50_x": clean_arr(iso_50),
        "iso50_y": clean_arr(ce_y_clasico),
        "iso80_x": [],
        "iso95_x": clean_arr(iso_95),
        "iso95_y": clean_arr(ce_y_clasico),
        "xlabel": xlab,
        "ylabel": ylab,
        "zlabel": ep,
        "title": ep
    }
