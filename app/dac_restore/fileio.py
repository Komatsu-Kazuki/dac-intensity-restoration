"""Readers and writers: SHELX HKLF 4 (.hkl), SHELXL instruction file (.ins/.res) and CIF (cell, symmetry, composition).

Only the cell, the space group and the chemical composition are taken from .ins/.cif; atom sites are ignored.
"""
import re
from dataclasses import dataclass, field
import numpy as np
import gemmi


# ------------------------------------------------------------------ HKLF 4
@dataclass
class HKLData:
    hkl: np.ndarray            # (M, 3) int
    I: np.ndarray              # (M,) float  (Fo^2)
    sig: np.ndarray            # (M,) float
    batch: np.ndarray          # (M,) int (0 when absent)
    n_skipped: int = 0


def read_hklf4(path):
    """SHELX HKLF 4: FORMAT(3I4, 2F8.2, I4) per line, terminated by a 0 0 0 line (anything after it is ignored).
    Falls back to whitespace splitting for lines that are not in the fixed format."""
    H, I, S, B = [], [], [], []
    skipped = 0
    with open(path, 'r', errors='replace') as f:
        for line in f:
            s = line.rstrip('\r\n')
            if not s.strip():
                continue
            try:
                h, k, l = int(s[0:4]), int(s[4:8]), int(s[8:12])
                fo, sg = float(s[12:20]), float(s[20:28])
                bt = int(s[28:32]) if s[28:32].strip() else 0
            except ValueError:
                p = s.split()
                try:
                    h, k, l = int(p[0]), int(p[1]), int(p[2]); fo, sg = float(p[3]), float(p[4])
                    bt = int(p[5]) if len(p) > 5 else 0
                except (ValueError, IndexError):
                    skipped += 1
                    continue
            if h == 0 and k == 0 and l == 0:
                break
            H.append((h, k, l)); I.append(fo); S.append(sg); B.append(bt)
    if not H:
        raise ValueError(f'{path}: no reflections found (HKLF 4 format expected)')
    return HKLData(np.array(H, int), np.array(I, float), np.array(S, float), np.array(B, int), skipped)


def _fmt_line(h, k, l, I, s, b, dec):
    f = f'%8.{dec}f'
    line = f'{h:4d}{k:4d}{l:4d}' + (f % I) + (f % s)
    if b:
        line += f'{b:4d}'
    return line


def write_hklf4(path, rows):
    """rows: iterable of (h, k, l, I, sigma, batch). Values are written with F8.2 when they fit, otherwise all
    intensities and sigmas are divided by a power of ten (SHELX refines an overall scale anyway).
    Returns the divisor used (1.0 when nothing was rescaled)."""
    rows = list(rows)
    vmax = max([abs(r[3]) for r in rows] + [abs(r[4]) for r in rows] + [0.0])
    vmin = min([r[3] for r in rows] + [0.0])
    div = 1.0
    while vmax / div >= 99999.995 or vmin / div <= -9999.995:
        div *= 10.0
    with open(path, 'w', newline='\r\n') as f:
        for h, k, l, I, s, b in rows:
            f.write(_fmt_line(int(h), int(k), int(l), I / div, s / div, int(b), 2) + '\n')
        f.write(_fmt_line(0, 0, 0, 0.0, 0.0, 0, 2) + '\n')
    return div


# ------------------------------------------------------------------ crystal information
@dataclass
class CrystalInfo:
    cell: tuple                      # a b c alpha beta gamma
    ops: gemmi.GroupOps
    sg: gemmi.SpaceGroup             # matching gemmi space group (setting of the file)
    composition: dict                # element -> number of atoms per unit cell
    wavelength: float = None
    source: str = ''
    notes: list = field(default_factory=list)

    @property
    def hall(self):
        return self.sg.hall

    def formula_per_cell(self):
        return ' '.join(f'{e}{_num(n)}' for e, n in self.composition.items())


def _num(x):
    return str(int(round(x))) if abs(x - round(x)) < 1e-6 else f'{x:g}'


def _element(sym):
    s = re.sub(r'[^A-Za-z]', '', sym)
    if not s:
        raise ValueError(f'unknown element "{sym}"')
    s = s[0].upper() + s[1:].lower()
    for cand in (s, s[:2], s[:1]):
        e = gemmi.Element(cand)
        if e.atomic_number > 0 and e.name.lower() == cand.lower():
            return e.name
    raise ValueError(f'unknown element "{sym}"')


def _spacegroup_from_ops(ops, notes):
    go = gemmi.GroupOps(ops) if not isinstance(ops, gemmi.GroupOps) else ops
    sg = gemmi.find_spacegroup_by_ops(go)
    if sg is None:
        raise ValueError('the symmetry operators do not match any space-group setting known to gemmi; '
                         'please give the space group in a standard or tabulated setting')
    return go, sg


_LATT = {1: [], 2: ['1/2,1/2,1/2'], 3: ['2/3,1/3,1/3', '1/3,2/3,2/3'], 4: ['0,1/2,1/2', '1/2,0,1/2', '1/2,1/2,0'],
         5: ['0,1/2,1/2'], 6: ['1/2,0,1/2'], 7: ['1/2,1/2,0']}


def _frac(t):
    if '/' in t:
        a, b = t.split('/'); return float(a) / float(b)
    return float(t)


def read_ins(path):
    """SHELXL .ins/.res: CELL, ZERR (Z), LATT, SYMM, SFAC, UNIT."""
    raw = open(path, 'r', errors='replace').read().replace('\r', '').split('\n')
    lines, buf = [], ''
    for ln in raw:                      # join continuation lines ('=' at the end)
        t = ln.split('!')[0].rstrip()
        if buf:
            t = buf + ' ' + t.strip(); buf = ''
        if t.endswith('='):
            buf = t[:-1]; continue
        lines.append(t)
    cell = wl = None; latt = 1; symm = []; sfac = []; unit = []; Z = None; notes = []
    for t in lines:
        p = t.split()
        if not p:
            continue
        key = p[0].upper()[:4]
        if key == 'CELL':
            wl = float(p[1]); cell = tuple(float(v) for v in p[2:8])
        elif key == 'ZERR':
            Z = float(p[1])
        elif key == 'LATT':
            latt = int(p[1])
        elif key == 'SYMM':
            symm.append(t.split(None, 1)[1].replace(' ', ''))
        elif key == 'SFAC':
            rest = p[1:]
            if len(rest) >= 2 and _isnum(rest[1]):   # long form: SFAC E a1 b1 ... (one element per line)
                sfac.append(rest[0])
            else:
                sfac.extend(rest)
        elif key == 'UNIT':
            unit = [float(v) for v in p[1:]]
        elif key in ('HKLF', 'END'):
            break
    if cell is None:
        raise ValueError(f'{path}: CELL instruction not found')
    if not sfac or not unit:
        raise ValueError(f'{path}: SFAC and UNIT are needed for the chemical composition')
    if len(unit) < len(sfac):
        raise ValueError(f'{path}: UNIT has fewer numbers than SFAC has elements')
    comp = {}
    for e, n in zip(sfac, unit):
        if n > 0:
            el = _element(e); comp[el] = comp.get(el, 0.0) + n
    # symmetry: identity + SYMM, centring vectors from |LATT|, inversion if LATT > 0
    base = [gemmi.Op('x,y,z')] + [gemmi.Op(s.lower()) for s in symm]
    if abs(latt) not in _LATT:
        raise ValueError(f'{path}: unknown LATT {latt}')
    cen = [gemmi.Op('x,y,z')]
    for v in _LATT[abs(latt)]:
        tx, ty, tz = v.split(',')
        cen.append(gemmi.Op(f'x+{tx},y+{ty},z+{tz}'))
    inv = gemmi.Op('-x,-y,-z')
    ops = []
    for c in cen:
        for o in base:
            ops.append(c * o)
            if latt > 0:
                ops.append(c * inv * o)
    go, sg = _spacegroup_from_ops(_unique_ops(ops), notes)
    if Z is not None:
        notes.append(f'Z = {Z:g} (ZERR)')
    return CrystalInfo(cell, go, sg, comp, wl, path, notes)


def _unique_ops(ops):
    seen, out = set(), []
    for o in ops:
        o = o.wrap()
        k = o.triplet()
        if k not in seen:
            seen.add(k); out.append(o)
    return out


def _isnum(s):
    try:
        float(s); return True
    except ValueError:
        return False


def parse_formula(s):
    s = s.strip().strip("'\"")
    out = {}
    for el, n in re.findall(r'([A-Z][a-z]?)\s*([0-9]*\.?[0-9]*)', s):
        out[_element(el)] = out.get(_element(el), 0.0) + (float(n) if n not in ('', '.') else 1.0)
    if not out:
        raise ValueError(f'cannot parse chemical formula "{s}"')
    return out


def read_cif(path, Z_override=None):
    """CIF: _cell_*, symmetry operators or space-group name, _chemical_formula_sum and _cell_formula_units_Z."""
    doc = gemmi.cif.read_file(str(path))
    block = None
    for b in doc:
        if b.find_value('_cell_length_a') is not None:
            block = b; break
    if block is None:
        raise ValueError(f'{path}: no data block with _cell_length_a')
    num = lambda tag: gemmi.cif.as_number(block.find_value(tag)) if block.find_value(tag) is not None else None
    cell = tuple(num(t) for t in ('_cell_length_a', '_cell_length_b', '_cell_length_c',
                                  '_cell_angle_alpha', '_cell_angle_beta', '_cell_angle_gamma'))
    if any(v is None or not np.isfinite(v) for v in cell):
        raise ValueError(f'{path}: incomplete cell parameters')
    notes = []
    ops = None
    for tag in ('_space_group_symop_operation_xyz', '_symmetry_equiv_pos_as_xyz', '_space_group_symop.operation_xyz'):
        col = block.find_values(tag)
        if col is not None and len(col) > 0:
            ops = [gemmi.Op(gemmi.cif.as_string(v).replace(' ', '').lower()) for v in col]
            break
    if ops is not None:
        go, sg = _spacegroup_from_ops(_unique_ops(ops), notes)
        notes.append('space group from the symmetry operators')
    else:
        sg = None
        for tag in ('_space_group_name_Hall', '_symmetry_space_group_name_Hall'):
            v = block.find_value(tag)
            if v and gemmi.cif.as_string(v).strip() not in ('?', '.'):
                sg = gemmi.find_spacegroup_by_ops(gemmi.symops_from_hall(gemmi.cif.as_string(v)))
                if sg: break
        if sg is None:
            for tag in ('_space_group_name_H-M_alt', '_symmetry_space_group_name_H-M', '_space_group_name_H-M'):
                v = block.find_value(tag)
                if v and gemmi.cif.as_string(v).strip() not in ('?', '.'):
                    sg = gemmi.find_spacegroup_by_name(gemmi.cif.as_string(v), alpha=cell[3], gamma=cell[5])
                    if sg: break
        if sg is None:
            v = num('_space_group_IT_number') or num('_symmetry_Int_Tables_number')
            if v:
                sg = gemmi.find_spacegroup_by_number(int(v))
                notes.append('space group from its number only (standard setting assumed)')
        if sg is None:
            raise ValueError(f'{path}: space group not found (symmetry operators, Hall or H-M symbol)')
        go = sg.operations()
    form = block.find_value('_chemical_formula_sum')
    Z = Z_override if Z_override else num('_cell_formula_units_Z')
    if form is not None and gemmi.cif.as_string(form).strip() not in ('?', '.'):
        f = parse_formula(gemmi.cif.as_string(form))
        if not Z or not np.isfinite(Z):
            raise ValueError(f'{path}: _cell_formula_units_Z is missing; enter Z in the program')
        comp = {e: n * Z for e, n in f.items()}
        notes.append(f'composition = ({gemmi.cif.as_string(form)}) x Z={Z:g}')
    else:
        try:   # fall back to atom sites if present
            st = gemmi.read_small_structure(str(path)); st.setup_cell_images()
            st.change_occupancies_to_crystallographic()
            comp = {}
            for s in st.get_all_unit_cell_sites():
                comp[s.element.name] = comp.get(s.element.name, 0.0) + s.occ
            if not comp: raise ValueError
            notes.append('composition from the atom sites')
        except Exception:
            raise ValueError(f'{path}: _chemical_formula_sum is missing')
    wl = num('_diffrn_radiation_wavelength')
    return CrystalInfo(cell, go, sg, comp, wl if wl and np.isfinite(wl) else None, path, notes)


def read_crystal_info(path, Z_override=None):
    p = str(path).lower()
    if p.endswith(('.ins', '.res')):
        info = read_ins(path)
        return info
    return read_cif(path, Z_override)
