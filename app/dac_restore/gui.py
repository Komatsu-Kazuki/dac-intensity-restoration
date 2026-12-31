"""Tkinter GUI: restore DAC-missing reflections of a SHELX HKLF 4 file."""
import os, sys, threading, queue, traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from . import fileio, __version__

from .core import DEFAULT_MODEL
FEATURES = [('Auto (from the model)', 'auto'), ('Sparse Patterson', 'sparse'), ('Patterson peak model', 'peak')]
LAUE = [('Auto', 'auto'), ('On', 'on'), ('Off', 'off')]


class App(ttk.Frame):
    def __init__(self, root):
        super().__init__(root, padding=10)
        self.root = root
        root.title(f'DAC missing-reflection restoration  v{__version__}')
        self.q = queue.Queue(); self.worker = None
        self.v = {k: tk.StringVar() for k in ('hkl', 'info', 'Z', 'model', 'out', 'dmin', 'srel', 'sabs', 'batch',
                                              'feature', 'laue')}
        self.v['srel'].set('0.3'); self.v['batch'].set('0')
        self.v['feature'].set(FEATURES[0][0]); self.v['laue'].set(LAUE[0][0])
        self.incl = tk.BooleanVar(value=True)
        if os.path.exists(DEFAULT_MODEL):
            self.v['model'].set(DEFAULT_MODEL)
        self._build()
        self.grid(sticky='nsew'); root.columnconfigure(0, weight=1); root.rowconfigure(0, weight=1)
        self.after(100, self._poll)
        if self.v['model'].get():
            self._model_info()

    # ------------------------------------------------------------ layout
    def _row(self, parent, r, label, var, browse=None, width=60):
        ttk.Label(parent, text=label).grid(row=r, column=0, sticky='w', padx=(0, 6), pady=2)
        e = ttk.Entry(parent, textvariable=var, width=width); e.grid(row=r, column=1, sticky='ew', pady=2)
        if browse:
            ttk.Button(parent, text='Browse…', command=browse).grid(row=r, column=2, padx=(6, 0))
        return e

    def _build(self):
        self.columnconfigure(0, weight=1)
        f1 = ttk.LabelFrame(self, text='Input', padding=8); f1.grid(row=0, column=0, sticky='ew'); f1.columnconfigure(1, weight=1)
        self._row(f1, 0, 'Reflections (SHELX HKLF 4 .hkl)', self.v['hkl'], self._pick_hkl)
        self._row(f1, 1, 'Cell, symmetry, composition (.cif / .ins / .res)', self.v['info'], self._pick_info)
        z = ttk.Frame(f1); z.grid(row=2, column=1, sticky='w')
        ttk.Label(f1, text='Z (only if missing in the CIF)').grid(row=2, column=0, sticky='w')
        ttk.Entry(z, textvariable=self.v['Z'], width=8).pack(side='left')
        ttk.Button(z, text='Check input', command=self._load_info).pack(side='left', padx=8)
        self.info_lbl = ttk.Label(f1, text='', foreground='#333', justify='left', wraplength=820)
        self.info_lbl.grid(row=3, column=0, columnspan=3, sticky='w', pady=(4, 0))

        f2 = ttk.LabelFrame(self, text='Model', padding=8); f2.grid(row=1, column=0, sticky='ew', pady=6); f2.columnconfigure(1, weight=1)
        self._row(f2, 0, 'Trained model (.pt)', self.v['model'], self._pick_model)
        ttk.Label(f2, text='Pre-completion input').grid(row=1, column=0, sticky='w')
        o = ttk.Frame(f2); o.grid(row=1, column=1, sticky='w')
        ttk.Combobox(o, textvariable=self.v['feature'], values=[a for a, _ in FEATURES], state='readonly', width=22).pack(side='left')
        ttk.Label(o, text='   Laue symmetrisation').pack(side='left')
        ttk.Combobox(o, textvariable=self.v['laue'], values=[a for a, _ in LAUE], state='readonly', width=6).pack(side='left', padx=4)
        self.model_lbl = ttk.Label(f2, text='', foreground='#333', justify='left', wraplength=820)
        self.model_lbl.grid(row=2, column=0, columnspan=3, sticky='w', pady=(4, 0))

        f3 = ttk.LabelFrame(self, text='Output', padding=8); f3.grid(row=2, column=0, sticky='ew'); f3.columnconfigure(1, weight=1)
        self._row(f3, 0, 'Output .hkl file', self.v['out'], self._pick_out)
        p = ttk.Frame(f3); p.grid(row=1, column=0, columnspan=3, sticky='w', pady=(4, 0))
        ttk.Label(p, text='Restore down to d_min (Å)').pack(side='left')
        ttk.Entry(p, textvariable=self.v['dmin'], width=7).pack(side='left', padx=4)
        ttk.Label(p, text='(blank = resolution of the data; not below 0.8 Å)').pack(side='left')
        p2 = ttk.Frame(f3); p2.grid(row=2, column=0, columnspan=3, sticky='w', pady=(4, 0))
        ttk.Label(p2, text='σ of restored reflections =').pack(side='left')
        ttk.Entry(p2, textvariable=self.v['srel'], width=6).pack(side='left', padx=3)
        ttk.Label(p2, text='× I +').pack(side='left')
        ttk.Entry(p2, textvariable=self.v['sabs'], width=9).pack(side='left', padx=3)
        ttk.Label(p2, text='(blank = median σ of the measured data)').pack(side='left')
        p3 = ttk.Frame(f3); p3.grid(row=3, column=0, columnspan=3, sticky='w', pady=(4, 0))
        ttk.Checkbutton(p3, text='Also write the measured reflections (unchanged)', variable=self.incl).pack(side='left')
        ttk.Label(p3, text='    Batch number of restored reflections').pack(side='left')
        ttk.Entry(p3, textvariable=self.v['batch'], width=4).pack(side='left', padx=4)
        ttk.Label(p3, text='(0 = none)').pack(side='left')

        b = ttk.Frame(self); b.grid(row=3, column=0, sticky='ew', pady=8); b.columnconfigure(1, weight=1)
        self.run_btn = ttk.Button(b, text='Restore', command=self._run); self.run_btn.grid(row=0, column=0)
        self.pb = ttk.Progressbar(b, maximum=1.0); self.pb.grid(row=0, column=1, sticky='ew', padx=8)
        self.status = ttk.Label(b, text='', width=24); self.status.grid(row=0, column=2)

        lf = ttk.LabelFrame(self, text='Log', padding=4); lf.grid(row=4, column=0, sticky='nsew'); self.rowconfigure(4, weight=1)
        lf.columnconfigure(0, weight=1); lf.rowconfigure(0, weight=1)
        self.log_t = tk.Text(lf, height=14, wrap='word', font=('Consolas', 9) if sys.platform.startswith('win') else ('Courier', 10))
        sb = ttk.Scrollbar(lf, command=self.log_t.yview); self.log_t.configure(yscrollcommand=sb.set)
        self.log_t.grid(row=0, column=0, sticky='nsew'); sb.grid(row=0, column=1, sticky='ns')

    # ------------------------------------------------------------ file pickers
    def _pick_hkl(self):
        p = filedialog.askopenfilename(title='HKLF 4 file', filetypes=[('SHELX hkl', '*.hkl *.HKL'), ('All', '*.*')])
        if p:
            self.v['hkl'].set(p)
            if not self.v['out'].get():
                self.v['out'].set(os.path.splitext(p)[0] + '_restored.hkl')
            if not self.v['info'].get():
                for ext in ('.ins', '.res', '.cif'):
                    c = os.path.splitext(p)[0] + ext
                    if os.path.exists(c):
                        self.v['info'].set(c); break
            self._load_info(quiet=True)

    def _pick_info(self):
        p = filedialog.askopenfilename(title='Cell, space group and composition',
                                       filetypes=[('CIF / SHELX ins', '*.cif *.ins *.res *.CIF *.INS *.RES'), ('All', '*.*')])
        if p:
            self.v['info'].set(p); self._load_info()

    def _pick_model(self):
        p = filedialog.askopenfilename(title='Trained model', initialdir=os.path.dirname(self.v['model'].get() or DEFAULT_MODEL),
                                       filetypes=[('PyTorch state dict', '*.pt *.pth'), ('All', '*.*')])
        if p:
            self.v['model'].set(p); self._model_info()

    def _pick_out(self):
        p = filedialog.asksaveasfilename(title='Output .hkl file', defaultextension='.hkl',
                                         initialfile=os.path.basename(self.v['out'].get() or 'restored.hkl'),
                                         filetypes=[('SHELX hkl', '*.hkl'), ('All', '*.*')])
        if p:
            self.v['out'].set(p)

    # ------------------------------------------------------------ helpers
    def _Z(self):
        z = self.v['Z'].get().strip()
        return float(z) if z else None

    def _load_info(self, quiet=False):
        txt = []
        try:
            if self.v['info'].get():
                info = fileio.read_crystal_info(self.v['info'].get(), self._Z())
                c = info.cell
                txt.append(f'Space group {info.sg.xhm()} (No. {info.sg.number})   cell {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}  {c[3]:.3f} {c[4]:.3f} {c[5]:.3f}')
                txt.append(f'Unit-cell contents {info.formula_per_cell()}' + (f'   λ = {info.wavelength:g} Å' if info.wavelength else ''))
                if self.v['hkl'].get() and os.path.exists(self.v['hkl'].get()):
                    from .core import d_of
                    d = fileio.read_hklf4(self.v['hkl'].get())
                    txt.append(f'{len(d.I)} reflections, d_min = {d_of(c, d.hkl).min():.3f} Å')
        except Exception as e:
            txt.append(f'Input error: {e}')
            if not quiet:
                messagebox.showerror('Input error', str(e))
        self.info_lbl.configure(text='\n'.join(txt))

    def _model_info(self):
        p = self.v['model'].get()
        if not p or not os.path.exists(p):
            self.model_lbl.configure(text=''); return
        try:
            from .core import model_profile
            prof, _ = model_profile(p)
            a = prof['arch']
            feat = {'sparse': 'sparse Patterson', 'peak': 'Patterson peak model'}.get(prof['feature'], prof['feature'])
            src = {'known weights': 'known weights', 'guess': 'guessed from the weights and file name'}.get(prof['source'], prof['source'])
            self.model_lbl.configure(text=f"{prof['name']}\n[{src}] pre-completion input: {feat}; Laue symmetrisation: {'on' if prof['laue'] else 'off'}"
                                          f"; U-Net width {a['base_w']}, cycles {a['K']}, Patterson CNN width {a['pw']}")
        except Exception as e:
            self.model_lbl.configure(text=f'Cannot read the model: {e}')

    def log(self, msg):
        self.q.put(('log', msg))

    def _poll(self):
        try:
            while True:
                kind, *a = self.q.get_nowait()
                if kind == 'log':
                    self.log_t.insert('end', a[0] + '\n'); self.log_t.see('end')
                elif kind == 'prog':
                    self.pb['value'] = a[0]; self.status.configure(text=a[1])
                elif kind == 'done':
                    self.run_btn.configure(state='normal')
                    if a[0]:
                        messagebox.showinfo('Finished', a[0])
                elif kind == 'error':
                    self.run_btn.configure(state='normal'); self.status.configure(text='error')
                    messagebox.showerror('Error', a[0])
        except queue.Empty:
            pass
        self.after(100, self._poll)

    # ------------------------------------------------------------ run
    def _make_options(self):
        from .core import Options
        f = lambda s, d: float(s) if s.strip() else d
        return Options(feature=dict(FEATURES)[self.v['feature'].get()], laue=dict(LAUE)[self.v['laue'].get()],
                       dmin_out=f(self.v['dmin'].get(), 0.0), sigma_rel=f(self.v['srel'].get(), 0.3),
                       sigma_abs=f(self.v['sabs'].get(), -1.0), batch_restored=int(f(self.v['batch'].get(), 0)),
                       include_measured=self.incl.get())

    def _run(self):
        if self.worker and self.worker.is_alive():
            return
        for k, name in (('hkl', 'the .hkl file'), ('info', 'the .cif/.ins file'), ('model', 'the model file'), ('out', 'the output file')):
            if not self.v[k].get().strip():
                messagebox.showwarning('Missing input', f'Please select {name}.'); return
        if os.path.abspath(self.v['out'].get()) == os.path.abspath(self.v['hkl'].get()):
            messagebox.showwarning('Output file', 'The output must differ from the input .hkl file.'); return
        try:
            opt = self._make_options()
        except ValueError as e:
            messagebox.showwarning('Invalid number', str(e)); return
        if 0 < opt.dmin_out < 0.8:
            messagebox.showwarning('d_min', 'The models were trained on d >= 0.8 Å. Please enter 0.8 or more.'); return
        args = (self.v['hkl'].get(), self.v['info'].get(), self._Z(), self.v['model'].get(), self.v['out'].get(), opt)
        self.run_btn.configure(state='disabled'); self.log_t.delete('1.0', 'end'); self.pb['value'] = 0
        self.worker = threading.Thread(target=self._work, args=args, daemon=True); self.worker.start()

    def _work(self, hkl, infop, Z, model, out, opt):
        try:
            from . import core
            self.log(f'Reflections: {hkl}\nStructure information: {infop}\nModel: {model}')
            data = fileio.read_hklf4(hkl)
            self.log(f'{len(data.I)} reflections read' + (f' ({data.n_skipped} unreadable lines skipped)' if data.n_skipped else ''))
            info = fileio.read_crystal_info(infop, Z)
            for n in info.notes:
                self.log('  ' + n)
            res = core.restore(data, info, model, opt, log=self.log, progress=lambda f, m='': self.q.put(('prog', f, m)))
            core.write_outputs(res, out, log=self.log, info=info, data_path=hkl, model_path=model)
            st = res.stats
            self.q.put(('done', f"{st['n_restored']} reflections restored.\nCompleteness (d >= {st['d_min_out']:.2f} Å, |h|,|k|,|l| <= {st['index_limit']}): "
                                f"{100 * st['completeness_before']:.1f}% → {100 * st['completeness_after']:.1f}%\n\n{out}"))
        except Exception as e:
            self.log(traceback.format_exc())
            self.q.put(('error', f'{type(e).__name__}: {e}'))


def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use('vista' if sys.platform.startswith('win') else 'clam')
    except tk.TclError:
        pass
    App(root)
    root.minsize(760, 640)
    root.mainloop()


if __name__ == '__main__':
    main()
