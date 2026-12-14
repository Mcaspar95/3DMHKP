"""Tk bounds panel; all optimization runs in a cancellable child process."""
import json
import math
import multiprocessing
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from instance_io import load_instance
from packing_bounds import METHODS, MODES, METHOD_DESCRIPTIONS, prepare_instance, bounds_worker


class BoundsPanel(ttk.Frame):
    def __init__(self, notebook, gui):
        super().__init__(notebook,padding=7)
        self.gui=gui;self.process=None;self.messages=None;self.pending=[];self.results=[]
        self.bind('<Destroy>',self._destroyed,add='+')
        ttk.Label(self,text='3D knapsack upper bounds',font=('TkDefaultFont',13,'bold')).pack(anchor='w')
        ttk.Label(self,text='Uses the instance and rotation setting from Configuration. One container only.\n'
                  'Bounds apply to revenue; routing and weight constraints are relaxed.\n'
                  'Binary models retain integer choices. LP models allow fractional choices.\n'
                  'Neither model constructs a feasible packing.',wraplength=510).pack(anchor='w',pady=8)
        self.method=tk.StringVar(value='Enhanced bound stack (v2)')
        self.mode=tk.StringVar(value=MODES[0]);self.limit=tk.StringVar(value='30')
        for title,var,options in [('Bound family',self.method,list(METHODS)),('Variables',self.mode,MODES)]:
            ttk.Label(self,text=title).pack(anchor='w')
            ttk.Combobox(self,textvariable=var,values=options,state='readonly',width=35).pack(fill='x',pady=(0,7))
        self.description=tk.StringVar(value=METHOD_DESCRIPTIONS[self.method.get()])
        self.method.trace_add('write',lambda *_:self.description.set(METHOD_DESCRIPTIONS[self.method.get()]))
        ttk.Label(self,textvariable=self.description,wraplength=510).pack(anchor='w',pady=(0,7))
        controls=ttk.Frame(self);controls.pack(fill='x')
        ttk.Label(controls,text='Solver limit (s/model)').pack(side='left')
        ttk.Entry(controls,textvariable=self.limit,width=9).pack(side='left',padx=8)
        buttons=ttk.Frame(self);buttons.pack(fill='x',pady=8)
        self.run_button=ttk.Button(buttons,text='Run selected',command=self.start);self.run_button.pack(side='left')
        self.all_button=ttk.Button(buttons,text='Run all families',command=lambda:self.start(True));self.all_button.pack(side='left',padx=8)
        self.export_button=ttk.Button(buttons,text='Export JSON…',command=self.export);self.export_button.pack(side='left')
        self.status=tk.StringVar(value='Ready. Stop cancels the active calculation.')
        ttk.Label(self,textvariable=self.status,wraplength=510).pack(anchor='w',pady=8)
        cols=('method','mode','upper','value','status','seconds')
        self.table=ttk.Treeview(self,columns=cols,show='headings',height=13)
        for key,title,width in zip(cols,('Family','Variables','Upper bound','Model value','Status','Seconds'),(160,115,90,90,150,65)):
            self.table.heading(key,text=title);self.table.column(key,width=width,minwidth=55)
        self.table.pack(fill='both',expand=True)
        bar=ttk.Scrollbar(self,orient='horizontal',command=self.table.xview);bar.pack(fill='x')
        self.table.configure(xscrollcommand=bar.set)
        ttk.Label(self,text='Model value is an objective of the relaxed model, not a feasible packing profit.\n'
                  'On a time limit, Upper bound uses the solver dual bound or the fractional-volume bound.\n'
                  'Each model has its own solver limit. Construction is additional; Stop cancels either phase.',wraplength=510).pack(anchor='w',pady=8)

    def start(self, all_methods=False):
        g=self.gui
        if g.running or g.population_frames:return
        try:
            limit=float(self.limit.get())
            if not math.isfinite(limit) or limit<=0:raise ValueError('Solver limit must be positive and finite')
            instance=load_instance(g.instance_path.get(),m=int(g.trucks.get()),gamma=float(g.gamma.get()))
            instance['allow_rotations']=g.allow_rotations.get()
            self.payload=prepare_instance(instance)
        except (ValueError,OSError) as exc:
            messagebox.showerror('Invalid bounds configuration',str(exc));return
        self.pending=list(METHODS) if all_methods else [self.method.get()]
        self.active_mode=self.mode.get();self.active_limit=limit
        self.results=[];self.table.delete(*self.table.get_children())
        g.running=True;g.stop_event=threading.Event();g.temperature_updates=None
        for button in (g.run_button,g.heuristic_run_button,g.heuristic_all_button,self.run_button,self.all_button):button.configure(state='disabled')
        g.stop_button.configure(state='normal');g.control_notebook.select(self)
        self.context=f"{self.payload['name']} | rotations {'on' if self.payload['allow_rotations'] else 'off'}"
        self._next()

    def _next(self):
        if self.gui.stop_event.is_set() or not self.pending:
            self._finish();return
        self.active_method=self.pending.pop(0)
        self.solver_deadline=None;self.fallback_result=None
        self.worker_started=time.monotonic()
        self.status.set(f'{self.context}\nRunning {self.active_method} ({self.active_mode})…')
        try:
            ctx=multiprocessing.get_context('spawn');self.messages=ctx.Queue()
            self.process=ctx.Process(target=bounds_worker,args=(self.messages,self.payload,self.active_method,self.active_mode,self.active_limit),daemon=True)
            self.process.start()
        except Exception as exc:
            self._cleanup();self.pending=[];self._finish(f'Could not start bounds worker: {exc}');return
        self.after(100,self._poll)

    def _poll(self):
        if self.gui.stop_event.is_set():
            self.pending=[];self._cleanup();self._finish();return
        try:
            kind,value=self.messages.get_nowait()
        except queue.Empty:
            if self.process.is_alive():
                if self.solver_deadline is not None and time.monotonic()>self.solver_deadline:
                    value=dict(self.fallback_result,seconds=time.monotonic()-self.worker_started)
                    self._cleanup();self._record_result(value);return
                self.after(100,self._poll);return
            # A process flushes its Queue before exit; recheck after observing exit.
            try:kind,value=self.messages.get(timeout=.05)
            except queue.Empty:
                code=self.process.exitcode;self._cleanup();self.pending=[]
                self._finish(f'Bounds worker exited without a result (code {code}).');return
        if kind=='progress':
            if value['phase']=='solving':
                self.solver_deadline=time.monotonic()+self.active_limit+5
                self.fallback_result=value['fallback']
                detail='Solving'
            else:
                detail='Building '+value.get('detail','model')
            self.status.set(f'{self.context}\n{self.active_method}: {detail}…')
            self.after(100,self._poll);return
        self._cleanup()
        if kind=='error':
            self.pending=[];self._finish(f'Bounds failed: {value}');return
        self._record_result(value)

    def _record_result(self,value):
        self.results.append(value)
        fmt=lambda x:'—' if x is None else f'{x:,.6f}'.rstrip('0').rstrip('.')
        self.table.insert('','end',values=(value['method'],value['mode'],fmt(value['upper_bound']),fmt(value['model_value']),value['status'],f"{value['seconds']:.3f}"))
        self.gui._append_status(f"{value['method']} ({value['mode']}): revenue UB {value['upper_bound']:.6g}; {value['status']}")
        self._next()

    def _destroyed(self,event):
        if event.widget is self:self._cleanup()

    def _cleanup(self):
        if self.process is not None:
            if self.process.is_alive():self.process.terminate()
            self.process.join(timeout=.5)
            if self.process.is_alive():self.process.kill();self.process.join(timeout=.5)
            self.process.close();self.process=None
        if self.messages is not None:self.messages.close();self.messages=None

    def _finish(self,error=None):
        self.gui._finish_display()
        self.run_button.configure(state='normal');self.all_button.configure(state='normal')
        self.status.set(error or f"{self.context}\n{'Stopped' if self.gui.stop_event.is_set() else 'Finished'}. {len(self.results)} result(s).")

    def export(self):
        if not self.results:return
        path=filedialog.asksaveasfilename(title='Export packing bounds',defaultextension='.json',filetypes=[('JSON','*.json')])
        if path:
            try:
                with open(path,'w',encoding='utf-8') as f:json.dump(self.results,f,indent=2)
            except OSError as exc:messagebox.showerror('Export failed',str(exc))
