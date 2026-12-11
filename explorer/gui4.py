"""Native Qt desktop. All database, reconstruction and export work stays off the GUI thread."""
from collections import OrderedDict
import json
import math
from pathlib import Path
import sys
import threading
import time
import numpy as np
from PIL import Image
from PySide6 import QtCore as C,QtGui as G,QtWidgets as W
from . import catalog4 as cat,queries4 as queries,control4 as control,settings4 as settings
from .frames4 import FrameCache,view,membership,atomic_png,reconstruct

STYLE='''
QWidget {background:#0d0f12;color:#e3e7ed;font-family:Segoe UI;font-size:12px;}
QMainWindow,QDialog {background:#0d0f12;} QFrame#sidebar {background:#111419;border-right:1px solid #252a32;}
QLabel#brand {font-size:21px;font-weight:650;color:white;} QLabel#heading {font-size:25px;font-weight:600;}
QLabel {background:transparent;} QLabel#muted {color:#96a1b0;} QLabel#metric {font-size:23px;font-weight:600;}
QFrame#card {background:#15191f;border:1px solid #282e37;border-radius:8px;}
QPushButton {background:#1b222b;border:1px solid #303947;border-radius:5px;padding:8px 12px;color:#e6ebf2;}
QPushButton:hover {background:#273443;border-color:#587088;} QPushButton:disabled {color:#59616c;}
QPushButton#primary {background:#13623e;border-color:#26845a;color:#def9e9;}
QPushButton#nav {text-align:left;background:transparent;border:none;padding:11px 14px;}
QPushButton#nav:checked {background:#20332c;color:#8ce4b8;}
QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox,QPlainTextEdit {background:#151a21;border:1px solid #303845;border-radius:4px;padding:6px;selection-background-color:#267c59;}
QTableWidget {background:#12161c;border:1px solid #2b333d;gridline-color:#28303a;}
QHeaderView::section {background:#1d252f;color:#bcc8d8;padding:7px;border:0;}
QScrollArea {border:0;} QToolTip {background:#223129;color:white;} QCheckBox {spacing:7px;}
QSplitter::handle {background:#29313d;} QProgressBar {border:0;background:#222b34;color:white;text-align:center;}
QProgressBar::chunk {background:#27845b;} QTabWidget::pane {border:1px solid #28303b;}
'''


def label(text='',name=None):
    x=W.QLabel(str(text))
    if name:x.setObjectName(name)
    return x
def button(text,fn=None,primary=False):
    b=W.QPushButton(text)
    if fn:b.clicked.connect(fn)
    if primary:b.setObjectName('primary')
    return b
def qimage(array):
    a=np.ascontiguousarray(array,dtype=np.uint8)
    return G.QImage(a.data,a.shape[1],a.shape[0],a.strides[0],G.QImage.Format_RGB888).copy()


class Signals(C.QObject):
    done=C.Signal(str,object);failed=C.Signal(str,str)
class Job(C.QRunnable):
    def __init__(self,key,fn,signals):super().__init__();self.key=key;self.fn=fn;self.signals=signals
    def run(self):
        try:self.signals.done.emit(self.key,self.fn())
        except Exception as exc:self.signals.failed.emit(self.key,str(exc))


class Workers(C.QObject):
    def __init__(self,parent):
        super().__init__(parent);self.pool=C.QThreadPool(self);self.pool.setMaxThreadCount(2);self.signals=Signals();self.callbacks={};self.sequence=0
        self.signals.done.connect(self.done);self.signals.failed.connect(self.failed);self.error=parent.error
    def submit(self,name,fn,callback=lambda x:None):
        if any(key.startswith(name+':') for key in self.callbacks) or len(self.callbacks)>=4:
            if name in ('action','export','control','start'):self.error('A task is pending; wait before submitting '+name+' again.')
            return False
        self.sequence+=1;key=name+':'+str(self.sequence);self.callbacks[key]=callback;self.pool.start(Job(key,fn,self.signals));return True
    @C.Slot(str,object)
    def done(self,key,result):
        callback=self.callbacks.pop(key,None)
        if callback:
            try:callback(result)
            except Exception as exc:self.error(str(exc))
    @C.Slot(str,str)
    def failed(self,key,error):self.callbacks.pop(key,None);self.error(error)


class Backend:
    def __init__(self,root):
        self.root=Path(root);self.frames=FrameCache(64);self.lock=threading.RLock();self.thumbnails=OrderedDict();self.cache_bytes=0
        self.cache_limit=int(settings.load(root)['thumbnail_cache_mib']*1024**2)
    def frame(self,record):
        with self.lock:return self.frames.get(record)
    def thumbnail(self,item,padding=4):
        key=(item['id'],padding)
        with self.lock:
            if key in self.thumbnails:self.thumbnails.move_to_end(key);return self.thumbnails[key]
        r=item['metadata'];crop=Image.fromarray(view(r,self.frame(r),'context',padding));factor=min(240/crop.width,180/crop.height);crop=crop.resize((max(1,int(crop.width*factor)),max(1,int(crop.height*factor))),Image.Resampling.NEAREST);result=qimage(np.asarray(crop));size=result.sizeInBytes()
        with self.lock:
            while self.thumbnails and self.cache_bytes+size>self.cache_limit:
                _,old=self.thumbnails.popitem(last=False);self.cache_bytes-=old.sizeInBytes()
            if size<=self.cache_limit:self.thumbnails[key]=result;self.cache_bytes+=size
        return result
    def gallery(self,offset,sort,filters,mode='unique',limit=15):
        def query(db):
            if mode=='raw':return [cat.detail(db,cat.serial(r[0])) for r in db.execute('SELECT l.discovery FROM p3_leaders x JOIN p4_links l ON l.record=x.record_id ORDER BY x.family LIMIT 15 OFFSET ?',(offset,))]
            return cat.listing(db,limit,offset,sort,filters,mode)
        items=queries.snapshot(self.root,query)
        for item in items:
            try:item['preview']=self.thumbnail(item)
            except Exception as exc:item['preview_error']=str(exc)
        return items
    def discovery(self,identifier):
        item=queries.snapshot(self.root,lambda db:cat.detail(db,identifier));r=item['metadata'];frame=self.frame(r);mask=np.zeros(frame.shape[:2],bool)
        if r.get('category')!='spatial':mask.reshape(-1)[membership(r,frame)]=True
        return item,frame,mask,qimage(frame)
    def action(self,action,args):
        from phase4 import write_action
        return write_action(self.root,action,args)


class PixelView(W.QGraphicsView):
    hovered=C.Signal(str);region=C.Signal(list)
    def __init__(self):
        super().__init__();self.setScene(W.QGraphicsScene(self));self.setDragMode(W.QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(W.QGraphicsView.AnchorUnderMouse);self.setMouseTracking(True);self.array=None;self.mask=None;self.grid=False;self.start=None
        self.rubber=W.QRubberBand(W.QRubberBand.Rectangle,self.viewport());self.setBackgroundBrush(G.QColor('#090b0e'));self.overlays=[]
    def set_image(self,array,mask,image):
        self.scene().clear();self.array=array;self.mask=mask;self.overlays=[]
        self.pixmap=self.scene().addPixmap(G.QPixmap.fromImage(image));self.pixmap.setTransformationMode(C.Qt.FastTransformation)
        self.scene().setSceneRect(0,0,array.shape[1],array.shape[0]);self.resetTransform();self.fitInView(self.sceneRect(),C.Qt.KeepAspectRatio)
    def focus(self,box,padding=4):
        x,y,w,h=box;self.fitInView(C.QRectF(x-padding,y-padding,w+2*padding,h+2*padding),C.Qt.KeepAspectRatio)
    def wheelEvent(self,event):self.scale(1.25 if event.angleDelta().y()>0 else .8,1.25 if event.angleDelta().y()>0 else .8)
    def mousePressEvent(self,event):
        if event.modifiers()&C.Qt.ShiftModifier and event.button()==C.Qt.LeftButton:
            self.start=event.position().toPoint();self.rubber.setGeometry(C.QRect(self.start,C.QSize()));self.rubber.show();return
        super().mousePressEvent(event)
    def mouseMoveEvent(self,event):
        if self.start is not None:self.rubber.setGeometry(C.QRect(self.start,event.position().toPoint()).normalized())
        if self.array is not None:
            p=self.mapToScene(event.position().toPoint());x,y=int(math.floor(p.x())),int(math.floor(p.y()))
            if 0<=y<self.array.shape[0] and 0<=x<self.array.shape[1]:
                r,g,b=map(int,self.array[y,x]);self.hovered.emit('({}, {})   RGB {}, {}, {}   #{:02X}{:02X}{:02X}   component {}'.format(x,y,r,g,b,r,g,b,'yes' if self.mask[y,x] else 'no'))
        super().mouseMoveEvent(event)
    def mouseReleaseEvent(self,event):
        if self.start is not None:
            a=self.mapToScene(self.start);b=self.mapToScene(event.position().toPoint());self.start=None;self.rubber.hide()
            if self.array is not None:
                x=max(0,int(min(a.x(),b.x())));y=max(0,int(min(a.y(),b.y())));right=min(self.array.shape[1],int(max(a.x(),b.x()))+1);bottom=min(self.array.shape[0],int(max(a.y(),b.y()))+1)
                if right>x and bottom>y:self.region.emit([x,y,right-x,bottom-y])
            return
        super().mouseReleaseEvent(event)
    def drawForeground(self,painter,rect):
        if not self.grid or self.transform().m11()<8:return
        painter.setPen(G.QPen(G.QColor(160,170,180,90),0))
        for x in range(max(0,int(rect.left())),min(self.array.shape[1],int(rect.right())+1)+1):painter.drawLine(C.QPointF(x,rect.top()),C.QPointF(x,rect.bottom()))
        for y in range(max(0,int(rect.top())),min(self.array.shape[0],int(rect.bottom())+1)+1):painter.drawLine(C.QPointF(rect.left(),y),C.QPointF(rect.right(),y))


class Viewer(W.QDialog):
    def __init__(self,window,item_ids,index=0):
        super().__init__(window);self.window=window;self.ids=item_ids;self.index=index;self.item=None;self.selected_region=None
        self.setWindowTitle('ImgReborn / discovery inspection');self.resize(1250,820);layout=W.QVBoxLayout(self)
        self.title=label('Loading discovery…','heading');layout.addWidget(self.title);toolbar=W.QHBoxLayout();layout.addLayout(toolbar)
        for text,fn in [('Previous',lambda:self.navigate(-1)),('Next',lambda:self.navigate(1)),('Original',self.original),('Context',self.context),('Exact box',lambda:self.context(0))]:toolbar.addWidget(button(text,fn))
        self.padding=W.QSpinBox();self.padding.setRange(0,256);self.padding.setValue(4);self.padding.setPrefix('Padding ');toolbar.addWidget(self.padding)
        self.overlay=W.QComboBox();self.overlay.addItems(['Clean','Outline','Mask','Bounding box']);self.overlay.currentIndexChanged.connect(self.draw_overlay);toolbar.addWidget(self.overlay)
        grid=W.QCheckBox('Pixel grid');grid.toggled.connect(self.set_grid);toolbar.addWidget(grid)
        split=W.QSplitter();layout.addWidget(split,1);self.canvas=PixelView();split.addWidget(self.canvas)
        side=W.QWidget();side.setMaximumWidth(360);sl=W.QVBoxLayout(side);split.addWidget(side);split.setSizes([850,350])
        self.custom_title=W.QLineEdit();self.custom_title.setPlaceholderText('Personal title');sl.addWidget(self.custom_title)
        self.tags=W.QLineEdit();self.tags.setPlaceholderText('Searchable tags');sl.addWidget(self.tags)
        self.notes=W.QPlainTextEdit();self.notes.setPlaceholderText('Personal notes, separate from scientific metadata');self.notes.setMaximumHeight(80);sl.addWidget(self.notes)
        row=W.QHBoxLayout();self.bookmark=W.QCheckBox('Bookmark');self.artwork=W.QCheckBox('Artwork');row.addWidget(self.bookmark);row.addWidget(self.artwork);sl.addLayout(row)
        self.rating=W.QSpinBox();self.rating.setRange(0,5);self.rating.setPrefix('Personal rating ');sl.addWidget(self.rating)
        sl.addWidget(button('Save curation',self.save,True));sl.addWidget(button('Preserve full original permanently',self.preserve))
        row=W.QHBoxLayout();self.collection_name=W.QLineEdit();self.collection_name.setPlaceholderText('Named collection');row.addWidget(self.collection_name);row.addWidget(button('Add',self.collect));sl.addLayout(row)
        sl.addWidget(button('Bookmark selected region',self.compose));sl.addWidget(label('Shift + drag selects a composition region.','muted'))
        self.metadata=W.QPlainTextEdit();self.metadata.setReadOnly(True);sl.addWidget(self.metadata,1)
        row=W.QHBoxLayout();layout.addLayout(row)
        for kind,text in [('original','Export original PNG'),('context','Export clean context'),('box','Export exact box'),('pixels','Export pixel enlargement'),('scientific','Export scientific view')]:row.addWidget(button(text,lambda checked=False,k=kind:self.export(k)))
        self.pixel=label('Hover to inspect exact original pixels. Wheel to zoom; drag to pan.','muted');layout.addWidget(self.pixel)
        self.canvas.hovered.connect(self.pixel.setText);self.canvas.region.connect(self.select_region)
        self.slideshow=C.QTimer(self);self.slideshow.setInterval(5000);self.slideshow.timeout.connect(lambda:self.navigate(1))
        row.addWidget(button('Slideshow',lambda:self.slideshow.stop() if self.slideshow.isActive() else self.slideshow.start()))
        row.addWidget(button('Full screen',lambda:self.showNormal() if self.isFullScreen() else self.showFullScreen()));self.load()
    def load(self):
        identifier=self.ids[self.index];self.window.work.submit('viewer',lambda:self.window.backend.discovery(identifier),self.loaded)
    def loaded(self,value):
        if value[0]['serial']!=self.ids[self.index]:self.load();return
        self.item,self.array,self.mask,image=value;r=self.item['metadata'];self.title.setText(self.item['serial']+'  /  '+(self.item['title'] or 'Untitled discovery'))
        self.custom_title.setText(self.item['title']);self.tags.setText(self.item['tags']);self.notes.setPlainText(self.item['notes']);self.rating.setValue(self.item['rating']);self.bookmark.setChecked(bool(self.item['bookmark']));self.artwork.setChecked(bool(self.item['artwork']))
        info={k:v for k,v in self.item.items() if k not in ('preview','preview_error')};self.metadata.setPlainText(json.dumps(info,indent=2,default=str));self.canvas.set_image(self.array,self.mask,image);self.context();self.draw_overlay()
    def navigate(self,delta):self.index=(self.index+delta)%len(self.ids);self.load()
    def original(self):
        if self.item:self.canvas.fitInView(self.canvas.sceneRect(),C.Qt.KeepAspectRatio)
    def context(self,padding=None):
        if self.item:self.canvas.focus(self.item['metadata'].get('region') or self.item['metadata']['box'],self.padding.value() if padding is None or isinstance(padding,bool) else padding)
    def set_grid(self,value):self.canvas.grid=value;self.canvas.viewport().update()
    def draw_overlay(self):
        if self.item is None:return
        for x in self.canvas.overlays:self.canvas.scene().removeItem(x)
        self.canvas.overlays=[];mode=self.overlay.currentText()
        if mode=='Bounding box':
            x,y,w,h=self.item['metadata']['box'];self.canvas.overlays.append(self.canvas.scene().addRect(x,y,w,h,G.QPen(G.QColor('#74ffc0'),0)))
        elif mode in ('Mask','Outline'):
            mask=self.mask
            if mode=='Outline':
                p=np.pad(mask,1);inside=mask.copy()
                for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):inside&=p[1+dy:1+dy+mask.shape[0],1+dx:1+dx+mask.shape[1]]
                mask=mask&~inside
            rgba=np.zeros((*mask.shape,4),np.uint8);rgba[mask]=[84,255,177,150 if mode=='Mask' else 255]
            im=G.QImage(rgba.data,rgba.shape[1],rgba.shape[0],rgba.strides[0],G.QImage.Format_RGBA8888).copy();self.canvas.overlays.append(self.canvas.scene().addPixmap(G.QPixmap.fromImage(im)))
    def save(self):
        changes=dict(title=self.custom_title.text(),notes=self.notes.toPlainText(),tags=self.tags.text(),bookmark=int(self.bookmark.isChecked()),artwork=int(self.artwork.isChecked()),rating=self.rating.value())
        self.window.action('curate',dict(serial=self.item['serial'],changes=changes),lambda _:self.load())
    def preserve(self):self.window.action('preserve',dict(serial=self.item['serial']),lambda result:self.window.notice('Protected original saved: '+str(result)))
    def collect(self):self.window.action('collection',dict(name=self.collection_name.text(),serial=self.item['serial']))
    def select_region(self,box):self.selected_region=box;self.pixel.setText('Selected region '+str(box)+' — bookmark it as a composition.')
    def compose(self):
        if not self.selected_region:self.window.notice('Shift + drag a region first.');return
        self.window.action('region',dict(serial=self.item['serial'],box=self.selected_region),lambda result:self.window.notice('Composition saved as '+str(result)))
    def export(self,kind):
        if self.item is None:return
        path,_=W.QFileDialog.getSaveFileName(self,'Export clean PNG',str(self.window.export_dir/(self.item['serial']+'_'+kind+'.png')),'PNG (*.png)')
        if path:
            record=dict(self.item['metadata']);padding=self.padding.value();array=self.array
            self.window.work.submit('export',lambda:atomic_png(view(record,array,kind,padding),path,self.window.root),lambda _:self.window.notice('Saved '+path))


class Plot(W.QWidget):
    def __init__(self):super().__init__();self.data=[];self.log=False;self.normalized=False;self.denominator=None;self.setMinimumHeight(300)
    def paintEvent(self,event):
        painter=G.QPainter(self);painter.fillRect(self.rect(),G.QColor('#12171d'));painter.setRenderHint(G.QPainter.Antialiasing)
        if not self.data:painter.setPen(G.QColor('#9ca9ba'));painter.drawText(25,35,'Choose a population and metric.');return
        left,top=55,30;width=max(100,self.width()-90);height=max(100,self.height()-90);n=len(self.data);values=[float(v) for b,v in self.data]
        if self.normalized:
            total=self.denominator if self.denominator is not None else sum(values);values=[v/max(1,total) for v in values]
        values=[math.log10(1+v) if self.log else v for v in values];maximum=max(values+[1e-12]);painter.setPen(G.QColor('#7c8a9b'));painter.drawRect(left,top,width,height)
        for i,((key,_),v) in enumerate(zip(self.data,values)):
            x=left+i*width/n;bar=height*v/maximum;painter.fillRect(C.QRectF(x+1,top+height-bar,max(1,width/n-2),bar),G.QColor('#469b79'))
            if n<=25:painter.save();painter.translate(x+4,top+height+14);painter.rotate(40);painter.drawText(0,0,str(key)[:14]);painter.restore()
        painter.drawText(5,top+10,'{:.3g}'.format(maximum));painter.drawText(5,top+height,'0')


class Window(W.QMainWindow):
    def __init__(self,root):
        super().__init__();self.root=Path(root);self.backend=Backend(root);self.export_dir=(self.root.parent/settings.load(root)['export_directory']).resolve();self.page_name='Overview';self.offset=0;self.items=[];self.generation=0;self.dialogs=[];self.populations=[]
        self.setWindowTitle('ImgReborn — Exploration & Archive');self.resize(1460,940);self.setMinimumSize(1080,720);self.work=Workers(self)
        host=W.QWidget();self.setCentralWidget(host);outer=W.QHBoxLayout(host);outer.setContentsMargins(0,0,0,0);outer.setSpacing(0)
        sidebar=W.QFrame();sidebar.setObjectName('sidebar');sidebar.setFixedWidth(205);nav=W.QVBoxLayout(sidebar);nav.setContentsMargins(18,22,18,18);outer.addWidget(sidebar)
        nav.addWidget(label('ImgReborn','brand'));nav.addSpacing(25);self.nav={}
        for group,names in [('EXPLORATION',['Overview','Discoveries','Statistics','Shape atlas','Records']),('COLLECTION',['Bookmarks','Artworks','Collections','Sessions','Settings'])]:
            nav.addWidget(label(group,'muted'))
            for name in names:
                b=button(name,lambda checked=False,n=name:self.select(n));b.setObjectName('nav');b.setCheckable(True);nav.addWidget(b);self.nav[name]=b
            nav.addSpacing(18)
        nav.addStretch();nav.addWidget(label('Independent engine\nLocal archive · Original pixels','muted'))
        self.main=W.QWidget();outer.addWidget(self.main,1);self.layout=W.QVBoxLayout(self.main);self.layout.setContentsMargins(25,22,25,16)
        top=W.QHBoxLayout();self.heading=label('Overview','heading');top.addWidget(self.heading);top.addStretch();self.status=label('Connecting…','muted');top.addWidget(self.status)
        for title,fn in [('Start',lambda:self.start(False)),('Resume stream',lambda:self.start(True)),('Pause',lambda:self.send('pause')),('Continue',lambda:self.send('resume')),('Stop',lambda:self.send('stop'))]:top.addWidget(button(title,fn,title=='Start'))
        top.addWidget(button('Find serial',self.find_serial));self.layout.addLayout(top);self.path_label=label(str(self.root),'muted');self.layout.addWidget(self.path_label)
        self.pages=W.QStackedWidget();self.layout.addWidget(self.pages,1);self.message=label('Closing this window leaves a running engine exploring independently.','muted');self.message.setWordWrap(True);self.layout.addWidget(self.message)
        self.build_dashboard();self.build_gallery();self.build_statistics();self.build_atlas();self.build_table();self.build_settings()
        self.timer=C.QTimer(self);self.timer.timeout.connect(self.refresh_status);self.timer.start(2500);self.select('Overview');self.refresh_status()
    def notice(self,text):self.message.setStyleSheet('');self.message.setText(str(text))
    def error(self,text):self.message.setText('Error: '+str(text));self.message.setStyleSheet('color:#f3ad91')
    def action(self,action,args,callback=None):self.work.submit('action',lambda:self.backend.action(action,args),callback or (lambda _:self.notice('Saved.')))
    def find_serial(self):
        value,ok=W.QInputDialog.getText(self,'Look up discovery','IR-00000001, or S-stream-id:frame')
        if not ok or not value.strip():return
        value=value.strip()
        if ':' in value:
            stream,frame=value.rsplit(':',1)
            try:frame=int(frame)
            except ValueError:self.error('Frame must be an integer');return
            def loaded(ids):
                if ids:self.open_viewer(ids[0],ids)
                else:self.notice('No archived components for this stream/frame.')
            self.work.submit('lookup',lambda:queries.snapshot(self.root,lambda db:[cat.serial(r[0]) for r in db.execute('SELECT id FROM p4_discoveries WHERE stream=? AND frame=? ORDER BY id',(stream,frame))]),loaded)
        else:self.open_viewer(value.upper())
    def start(self,resume):self.work.submit('start',lambda:control.launch(self.root,resume),lambda x:self.notice('Engine started independently. PID '+str(x['pid'])))
    def send(self,action):self.work.submit('control',lambda:control.request(self.root,action),lambda _:self.notice('Engine '+action+' acknowledged.'))
    def refresh_status(self):self.work.submit('overview',lambda:queries.overview(self.root),self.dashboard_loaded)
    def build_dashboard(self):
        page=W.QWidget();layout=W.QVBoxLayout(page);self.metrics={};grid=W.QGridLayout();layout.addLayout(grid)
        for i,name in enumerate(['Confirmed images','Throughput','GPU core','Pixels explored','Eligible components','Thermal pause','Lifetime RGB bytes','Bookmarks / art','Session confirmed','Database / originals','System RAM','GPU fan']):
            card=W.QFrame();card.setObjectName('card');v=W.QVBoxLayout(card);v.addWidget(label(name,'muted'));value=label('—','metric');v.addWidget(value);grid.addWidget(card,i//4,i%4);self.metrics[name]=value
        self.telemetry=label('Waiting for telemetry…','muted');self.telemetry.setWordWrap(True);layout.addWidget(self.telemetry);self.progress=W.QProgressBar();self.progress.setRange(0,1000);self.progress.setMaximumHeight(18);layout.addWidget(self.progress)
        layout.addWidget(label('Recent unique discoveries','brand'));self.recent=W.QHBoxLayout();layout.addLayout(self.recent,1);layout.addStretch()
        layout.addWidget(button('Initialize / migrate permanent discovery catalog',lambda:self.action('migrate',{},lambda _:self.select('Discoveries'))));self.dashboard_page=page;self.pages.addWidget(page);self.last_recent=0
    def dashboard_loaded(self,data):
        s=data['state'];values=s.get('values',{});h=s.get('hardware',{});active=s.get('fresh') and not s.get('finished');state=s.get('state','offline') if active else 'Offline / historical archive'
        self.status.setText('● '+state);self.status.setStyleSheet('color:#79dbab' if active else 'color:#a7b0be')
        if s.get('state')=='error':self.error(s.get('error') or 'Engine stopped with an error. See phase4_errors.log / phase4_engine.log in the data directory. Resume requires a compatible Phase 4 stream; Start creates a new one.')
        fraction=values.get('confirmed_session_frames',0)/s['target_frames'] if s.get('target_frames') else s.get('elapsed',0)/s['duration_limit'] if s.get('duration_limit') else None
        self.progress.setValue(int(min(1,fraction)*1000) if fraction is not None else 0);self.progress.setFormat('{:.1%}'.format(min(1,fraction)) if fraction is not None else 'Continuous exploration' if active else 'Archive offline')
        fmt=lambda n:'{:,.0f}'.format(n)
        self.metrics['Confirmed images'].setText(fmt(data['confirmed']));self.metrics['Throughput'].setText(str(values.get('average_fps','—'))+' FPS')
        self.metrics['GPU core'].setText(str(h.get('temperature','—'))+' °C');self.metrics['Pixels explored'].setText('{:.3f} B'.format(data['pixels']/1e9));self.metrics['Eligible components'].setText(fmt(data['eligible']))
        self.metrics['Thermal pause'].setText('{:.1f}s / {:.1f}%'.format(s.get('thermal_paused',0),s.get('thermal_percent',0)));self.metrics['Lifetime RGB bytes'].setText('{:.2f} GiB'.format(data['rgb_bytes']/1024**3));self.metrics['Bookmarks / art'].setText('{} / {}'.format(data.get('bookmarks',0),data.get('artworks',0)))
        self.metrics['Session confirmed'].setText(fmt(values.get('confirmed_session_frames',0)));self.metrics['Database / originals'].setText('{:.1f} / {:.1f} MiB'.format(data.get('database_bytes',0)/1024**2,data.get('original_bytes',0)/1024**2));ram=data.get('system_ram',{});self.metrics['System RAM'].setText('{}% / {:.1f} GiB'.format(ram.get('percent','—'),ram.get('total',0)/1024**3));self.metrics['GPU fan'].setText(str(h['fan'])+'%' if h.get('fan') is not None else 'Unsupported')
        self.telemetry.setText('Session {:.0f}s · current {} FPS · average/effective {} FPS · GPU {}% · fan {}% · {} MHz · {} W · VRAM {} MiB · RAM {:.1f} MiB\nCore hotspot: {} · neighbor comparisons {} · skipped {} · inflight {}\nStream run {} · seed {} · checkpoint next {} · telemetry age {:.1f}s'.format(
            s.get('elapsed',0),values.get('current_fps','—'),values.get('average_fps','—'),h.get('utilization','—'),h.get('fan','unsupported'),h.get('clock','—'),h.get('power','—'),h.get('memory','—'),h.get('process_ram_mib',0),h.get('hotspot') or 'unsupported',fmt(data['comparisons']),data['skipped'],data['inflight'],s.get('run','—'),s.get('seed','—'),s.get('next_frame','—'),s.get('telemetry_age',0)))
        if not data['catalog_ready']:self.notice('Phase 3 archive detected. Stop its writer once, then initialize the catalog. Existing Phase 3 runs remain independently usable.')
        elif self.page_name=='Overview' and time.monotonic()-self.last_recent>15:
            self.last_recent=time.monotonic();self.work.submit('recent',lambda:self.backend.gallery(0,'recent',{},limit=4),self.recent_loaded)
    def clear_layout(self,layout):
        while layout.count():
            item=layout.takeAt(0)
            if item.widget():item.widget().deleteLater()
            elif item.layout():self.clear_layout(item.layout())
    def recent_loaded(self,items):
        self.clear_layout(self.recent)
        for item in items[:4]:self.recent.addWidget(self.card(item,[x['serial'] for x in items]))
    def build_gallery(self):
        page=W.QWidget();layout=W.QVBoxLayout(page);filters=W.QHBoxLayout();layout.addLayout(filters)
        self.search=W.QLineEdit();self.search.setPlaceholderText('Search personal titles, tags, notes');filters.addWidget(self.search,2)
        self.sort=W.QComboBox();self.sort.addItems(list(cat.SORTS));self.sort.setToolTip('Rarity is a conservative model-specific bound, not a universal or empirically calibrated probability. Geometry and art remain independent heuristic rankings.');filters.addWidget(self.sort)
        self.gallery_mode=W.QComboBox();self.gallery_mode.addItems(['unique','frames','raw']);filters.addWidget(self.gallery_mode)
        self.collection_filter=W.QComboBox();self.collection_filter.addItem('All collections','');self.collection_filter.currentIndexChanged.connect(lambda _:self.reload_gallery() if self.page_name=='Collections' else None);filters.addWidget(self.collection_filter)
        self.category=W.QLineEdit();self.category.setPlaceholderText('Shape category');filters.addWidget(self.category)
        self.tolerance=W.QLineEdit();self.tolerance.setPlaceholderText('Tolerance');self.tolerance.setMaximumWidth(85);filters.addWidget(self.tolerance)
        filters.addWidget(button('Apply',self.reload_gallery));filters.addWidget(button('Advanced filters',self.advanced_filters));self.extra_filters={}
        scroll=W.QScrollArea();scroll.setWidgetResizable(True);container=W.QWidget();self.cards=W.QGridLayout(container);self.cards.setAlignment(C.Qt.AlignTop);scroll.setWidget(container);layout.addWidget(scroll,1)
        row=W.QHBoxLayout();layout.addLayout(row);row.addWidget(button('Previous page',lambda:self.turn(-1)));row.addWidget(button('Next page',lambda:self.turn(1)));self.page_label=label('Page 1','muted');row.addWidget(self.page_label);row.addStretch();row.addWidget(button('Compare selected',self.compare));row.addWidget(button('Export contact sheet',self.gallery_export));self.gallery_page=page;self.pages.addWidget(page)
    def advanced_filters(self):
        text,ok=W.QInputDialog.getMultiLineText(self,'Exact archive filters','JSON fields: stream, generator, canonical, area_min, area_max, date_from/date_to (Unix seconds), collection, bookmark, run',json.dumps(self.extra_filters,indent=2))
        if ok:
            try:self.extra_filters=json.loads(text);self.reload_gallery()
            except ValueError as exc:self.error(str(exc))
    def reload_gallery(self):
        self.generation+=1;generation=self.generation;f=dict(self.extra_filters);f.update(query=self.search.text(),category=self.category.text(),tolerance=self.tolerance.text())
        if self.page_name=='Bookmarks':f['bookmark']=1
        if self.page_name=='Artworks':f['artwork']=1
        if self.page_name=='Collections' and self.collection_filter.currentData():f['collection']=self.collection_filter.currentData()
        if self.page_name=='Collections' and 'collection' not in f:self.notice('Use Advanced filters → collection, or create a collection in a discovery viewer.')
        offset=self.offset;sort=self.sort.currentText();mode=self.gallery_mode.currentText()
        self.work.submit('gallery',lambda:self.backend.gallery(offset,sort,f,mode),lambda x:self.gallery_loaded(x,generation))
    def gallery_loaded(self,items,generation):
        if generation!=self.generation:self.reload_gallery();return
        self.items=items;self.clear_layout(self.cards);ids=[r['serial'] for r in items];self.selected=[]
        for i,item in enumerate(items):self.cards.addWidget(self.card(item,ids,True),i//3,i%3)
        self.page_label.setText('Page {} / {} unique entries shown'.format(self.offset//15+1,len(items)))
    def card(self,item,ids,selectable=False):
        card=W.QFrame();card.setObjectName('card');card.setMaximumHeight(365);layout=W.QVBoxLayout(card);layout.setAlignment(C.Qt.AlignTop);preview=button('Preview unavailable' if 'preview' not in item else '',lambda:self.open_viewer(item['serial'],ids))
        if 'preview' in item:preview.setIcon(G.QIcon(G.QPixmap.fromImage(item['preview'])));preview.setIconSize(C.QSize(240,180))
        preview.setMinimumHeight(185);layout.addWidget(preview);row=W.QHBoxLayout();row.addWidget(label(item['serial']));row.addStretch()
        if selectable:
            select=W.QCheckBox('Compare');select.toggled.connect(lambda yes,s=item['serial']:self.selected.append(s) if yes else self.selected.remove(s));row.addWidget(select)
        layout.addLayout(row);r=item['metadata'];caption=label(item['title'] or 'Area {} · {}'.format(item['area'],', '.join(r.get('categories',[]))));caption.setWordWrap(True);caption.setMaximumHeight(40);layout.addWidget(caption)
        info=label('Frame {} · RGB range {}\nTolerances {}\n{}'.format(item['frame'],item['colour_range'],', '.join(map(str,item['tolerances'])),time.strftime('%Y-%m-%d %H:%M',time.localtime(item['created']))),'muted');info.setWordWrap(True);layout.addWidget(info)
        star=button('Bookmarked' if item['bookmark'] else 'Bookmark',lambda:self.action('curate',dict(serial=item['serial'],changes={'bookmark':int(not item['bookmark'])}),lambda _:self.reload_gallery() if self.page_name!='Overview' else self.refresh_status()));layout.addWidget(star)
        card.setToolTip('\n'.join(item['record_categories']));return card
    def turn(self,delta):self.offset=max(0,self.offset+15*delta);self.reload_gallery()
    def open_viewer(self,identifier,ids=None):
        ids=ids or [identifier];dialog=Viewer(self,ids,ids.index(identifier));self.dialogs.append(dialog);dialog.setAttribute(C.Qt.WA_DeleteOnClose);dialog.destroyed.connect(lambda:self.dialogs.remove(dialog) if dialog in self.dialogs else None);dialog.show()
    def compare(self):
        if len(getattr(self,'selected',[]))<2:self.notice('Select two to four discoveries.');return
        identifiers=self.selected[:4]
        def loaded(values):
            dialog=W.QDialog(self);dialog.setWindowTitle('Clean side-by-side comparison');dialog.resize(1250,700);grid=W.QGridLayout(dialog)
            for i,(item,array,mask,image) in enumerate(values):
                panel=W.QWidget();v=W.QVBoxLayout(panel);v.addWidget(label(item['serial']));canvas=PixelView();v.addWidget(canvas);canvas.set_image(array,mask,image);canvas.focus(item['metadata']['box']);grid.addWidget(panel,i//2,i%2)
            self.dialogs.append(dialog);dialog.show()
        self.work.submit('compare',lambda:[self.backend.discovery(s) for s in identifiers],loaded)
    def gallery_export(self):
        path,_=W.QFileDialog.getSaveFileName(self,'Export static sheet',str(self.export_dir/'discoveries.png'),'PNG (*.png)')
        if path:
            from .gallery4 import export_gallery
            sort=self.sort.currentText();mode='art' if self.page_name=='Artworks' else self.gallery_mode.currentText()
            self.work.submit('sheet',lambda:queries.snapshot(self.root,lambda db:export_gallery(db,path,10,sort,mode)),lambda _:self.notice('Saved '+path))
    def build_statistics(self):
        page=W.QWidget();layout=W.QVBoxLayout(page);row=W.QHBoxLayout();layout.addLayout(row)
        self.population=W.QComboBox();row.addWidget(self.population,2);self.metric_select=W.QComboBox();self.metric_select.addItems(['area','colour_range','colour_variance','canonical_shape','category','circularity','radial_consistency','symmetry','linearity','rectangularity','hole_count','line_length_h','line_length_v','joint_area_range_symmetry','record_interval_confirmed_frames_plus_one','neighbor_match']);row.addWidget(self.metric_select)
        self.session=W.QLineEdit();self.session.setPlaceholderText('Optional exact session ID');row.addWidget(self.session);row.addWidget(button('Refresh',self.load_stats))
        self.plot=Plot();layout.addWidget(self.plot,1);self.stats_info=label('Population denominators and assumptions appear here.','muted');self.stats_info.setWordWrap(True);layout.addWidget(self.stats_info)
        self.stats_table=W.QTableWidget();self.stats_table.setMaximumHeight(230);layout.addWidget(self.stats_table)
        row=W.QHBoxLayout();layout.addLayout(row);log=W.QCheckBox('Log10(1+count)');log.toggled.connect(lambda x:self.plot_option('log',x));row.addWidget(log);norm=W.QCheckBox('Normalized bin frequencies');norm.toggled.connect(lambda x:self.plot_option('normalized',x));row.addWidget(norm)
        for text,kind in [('Export JSON','json'),('Export CSV','csv'),('Export chart PNG','png')]:row.addWidget(button(text,lambda checked=False,k=kind:self.stats_export(k)))
        row.addWidget(button('Compare populations',self.compare_populations))
        self.statistics_page=page;self.pages.addWidget(page);self.stats_result=None
    def plot_option(self,key,value):setattr(self.plot,key,value);self.plot.update()
    def compare_populations(self):
        labels=['t{} / {} / {}'.format(r['model']['tolerance'],r['model']['population'],r['id'][:12]) for r in self.populations]
        if not labels or not self.population.currentData():return
        text,ok=W.QInputDialog.getItem(self,'Compare separate populations','Second population (never pooled)',labels,0,False)
        if not ok:return
        ids=[self.population.currentData(),self.populations[labels.index(text)]['id']];metric=self.metric_select.currentText()
        def loaded(values):
            dialog=W.QDialog(self);dialog.setWindowTitle('Independent population comparison');dialog.resize(1250,600);row=W.QHBoxLayout(dialog)
            for value in values:
                panel=W.QWidget();v=W.QVBoxLayout(panel);m=value['model'];v.addWidget(label('t{} / {} / {}'.format(m['tolerance'],m['population'],value['population'][:12])));v.addWidget(label('eligible {} / evaluated {}'.format(value['eligible'],value['evaluated']),'muted'));plot=Plot();plot.data=value['bins'];plot.denominator=value['evaluated'];plot.log=self.plot.log;plot.normalized=self.plot.normalized;v.addWidget(plot);row.addWidget(panel)
            self.dialogs.append(dialog);dialog.show()
        self.work.submit('compare-statistics',lambda:queries.snapshot(self.root,lambda db:[queries.distribution(db,pop,metric) for pop in ids]),loaded)
    def load_populations(self):
        def loaded(rows):
            self.populations=rows;self.population.clear();self.atlas_population.clear()
            for row in rows:
                m=row['model'];text='{}×{} / t{} / {} / {}'.format(m['width'],m['height'],m['tolerance'],m['population'],row['id'][:10]);self.population.addItem(text,row['id']);self.atlas_population.addItem(text,row['id'])
        self.work.submit('populations',lambda:queries.snapshot(self.root,queries.populations),loaded)
    def load_stats(self):
        pop=self.population.currentData();metric=self.metric_select.currentText();run=self.session.text().strip() or None
        if pop:self.work.submit('stats',lambda:queries.snapshot(self.root,lambda db:queries.distribution(db,pop,metric,run)),self.stats_loaded)
    def stats_loaded(self,result):
        self.stats_result=result;self.plot.denominator=result['evaluated']
        def key(row):
            try:return (0,int(row[0]))
            except ValueError:return (1,str(row[0]))
        self.plot.data=sorted(result['bins'],key=key);self.plot.update();self.stats_info.setText('Eligible {:,} · evaluated {:,} · missing {:,}\n{}\n{}\n{}'.format(result['eligible'],result['evaluated'],result['eligible']-result['evaluated'],result['explanation'],result['session_coverage'],('Observed pair frequency {} / iid theoretical {}'.format(result.get('observed_frequency'),result.get('theoretical_iid_frequency')) if 'observed_frequency' in result else 'No calibrated universal probability is implied.')))
        self.fill_table(self.stats_table,['bin','count'],[dict(bin=b,count=n) for b,n in self.plot.data])
    def stats_export(self,kind):
        if not self.stats_result:return
        path,_=W.QFileDialog.getSaveFileName(self,'Export statistics',str(self.export_dir/('statistics.'+kind)))
        if not path:return
        if kind=='png':
            if Path(path).exists():self.error('Export path already exists');return
            self.plot.grab().save(path);self.notice('Saved '+path)
        else:self.work.submit('stats-export',lambda:queries.export_statistics(self.stats_result,path),lambda _:self.notice('Saved '+path))
    def build_atlas(self):
        page=W.QWidget();layout=W.QVBoxLayout(page);row=W.QHBoxLayout();layout.addLayout(row);self.atlas_population=W.QComboBox();row.addWidget(self.atlas_population,1);self.atlas_area=W.QSpinBox();self.atlas_area.setRange(4,128);self.atlas_area.setValue(4);row.addWidget(self.atlas_area);row.addWidget(button('Load shapes',self.load_atlas))
        scroll=W.QScrollArea();scroll.setWidgetResizable(True);container=W.QWidget();self.atlas_grid=W.QGridLayout(container);self.atlas_grid.setAlignment(C.Qt.AlignTop);scroll.setWidget(container);layout.addWidget(scroll)
        paging=W.QHBoxLayout();layout.addLayout(paging);paging.addWidget(button('Previous shapes',lambda:self.atlas_turn(-1)));paging.addWidget(button('Next shapes',lambda:self.atlas_turn(1)));self.atlas_page_label=label('','muted');paging.addWidget(self.atlas_page_label);self.atlas_offset=0;self.atlas_rows=[]
        layout.addWidget(label('Catalogs through area 8 include unobserved shapes. Higher areas show observed identities only. Frequencies are conditional on area; an observed shape need not have an archived specimen.','muted'));self.atlas_page=page;self.pages.addWidget(page)
    def load_atlas(self):
        pop=self.atlas_population.currentData();area=self.atlas_area.value()
        if pop:self.work.submit('atlas',lambda:queries.snapshot(self.root,lambda db:queries.atlas(db,pop,area)),self.atlas_loaded)
    def atlas_loaded(self,rows):
        self.atlas_rows=rows;self.atlas_offset=0;self.render_atlas()
    def atlas_turn(self,delta):
        self.atlas_offset=min(max(0,len(self.atlas_rows)-1)//120*120,max(0,self.atlas_offset+delta*120));self.render_atlas()
    def render_atlas(self):
        self.clear_layout(self.atlas_grid)
        rows=self.atlas_rows[self.atlas_offset:self.atlas_offset+120];self.atlas_page_label.setText('{}–{} of {}'.format(self.atlas_offset+1 if rows else 0,self.atlas_offset+len(rows),len(self.atlas_rows)))
        for i,r in enumerate(rows):
            card=W.QFrame();card.setObjectName('card');v=W.QVBoxLayout(card)
            if r['points']:
                pts=r['points'];a=np.full((max(y for x,y in pts)+2,max(x for x,y in pts)+2,3),[20,26,32],np.uint8)
                for x,y in pts:a[y,x]=[107,217,167]
                im=qimage(np.asarray(Image.fromarray(a).resize((120,120),Image.Resampling.NEAREST)));pic=label();pic.setPixmap(G.QPixmap.fromImage(im));v.addWidget(pic)
            v.addWidget(label('{} pixels · {} observations'.format(r['area'],r['count'])));v.addWidget(label('D4 orientations: '+str(r['orientations']),'muted'));v.addWidget(label('f(area) '+str(r['frequency_given_area']),'muted'));v.addWidget(label(r['canonical'][:18],'muted'))
            if r['specimen']:v.addWidget(button(r['specimen'],lambda checked=False,s=r['specimen']:self.open_viewer(s)))
            else:v.addWidget(label('No archived specimen','muted'))
            self.atlas_grid.addWidget(card,i//4,i%4)
    def build_table(self):
        page=W.QWidget();layout=W.QVBoxLayout(page);row=W.QHBoxLayout();layout.addLayout(row);row.addWidget(button('Refresh',self.load_table));row.addWidget(button('Inspect selected discovery',self.inspect_record));row.addWidget(button('Storage inspection',self.inspect_storage));self.record_family=W.QLineEdit();self.record_family.setPlaceholderText('Optional exact record family');row.addWidget(self.record_family);self.record_offset=0;row.addWidget(button('Earlier records',lambda:self.record_page(1)));row.addWidget(button('Later records',lambda:self.record_page(-1)));row.addWidget(button('Progression',self.record_progression));self.table=W.QTableWidget();self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows);layout.addWidget(self.table,1);self.table_page=page;self.pages.addWidget(page);self.table_rows=[]
    def record_page(self,delta):self.record_offset=max(0,self.record_offset+200*delta);self.load_table()
    def record_progression(self):
        i=self.table.currentRow()
        if not 0<=i<len(self.table_rows) or not self.table_rows[i].get('family'):self.notice('Select a scientific record family first.');return
        family=self.table_rows[i]['family']
        def loaded(rows):
            dialog=W.QDialog(self);dialog.setWindowTitle('Record progression / '+family);dialog.resize(1100,600);layout=W.QVBoxLayout(dialog);layout.addWidget(label('Chronological promotions within one exact objective/population. Bar height is the first ranking coordinate; not a universal probability.','muted'));plot=Plot();plot.data=[(str(r['frame']),json.loads(r['rank'])[0]) for r in reversed(rows)];layout.addWidget(plot);self.dialogs.append(dialog);dialog.show()
        self.work.submit('progression',lambda:queries.snapshot(self.root,lambda db:queries.records(db,5000,0,family)),loaded)
    def fill_table(self,widget,columns,rows):
        widget.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        widget.clear();widget.setColumnCount(len(columns));widget.setHorizontalHeaderLabels(columns);widget.setRowCount(min(1000,len(rows)))
        for i,row in enumerate(rows[:1000]):
            for j,key in enumerate(columns):
                value=row.get(key,'');text=json.dumps(value,default=str) if isinstance(value,(dict,list)) else str(value);widget.setItem(i,j,W.QTableWidgetItem(text))
                if key in ('created','started','ended') and isinstance(value,(int,float)) and value>0:widget.item(i,j).setText(time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(value)))
        widget.resizeColumnsToContents();widget.horizontalHeader().setStretchLastSection(True)
    def load_table(self):
        kind=self.page_name;offset=self.record_offset;family=self.record_family.text().strip() or None
        def query(db):
            if kind=='Sessions':return queries.sessions(db)
            return queries.records(db,200,offset,family)
        def loaded(rows):
            self.table_rows=rows;columns=['id','seed','started','ended','confirmed','skipped','inflight','runtime','thermal_paused','state','effective_fps','invocations','settings'] if kind=='Sessions' else ['serial','family','frame','created','rank','confirmed']
            self.fill_table(self.table,columns,rows)
        self.work.submit('table',lambda:queries.snapshot(self.root,query),loaded)
    def inspect_record(self):
        i=self.table.currentRow()
        if 0<=i<len(self.table_rows) and self.table_rows[i].get('serial'):self.open_viewer(self.table_rows[i]['serial'])
    def inspect_storage(self):self.work.submit('storage',lambda:queries.storage(self.root),lambda r:self.notice('Storage bytes: '+json.dumps(r)+' · in-memory thumbnail cache '+str(self.backend.cache_bytes)))
    def build_settings(self):
        page=W.QWidget();layout=W.QVBoxLayout(page);layout.addWidget(label('Settings apply to the next engine process. Detector changes create new statistical populations. Pause/resume/stop and curation are live controls.','muted'))
        scroll=W.QScrollArea();scroll.setWidgetResizable(True);container=W.QWidget();form=W.QFormLayout(container);self.setting_fields={}
        for key,value in settings.load(self.root).items():
            edit=W.QLineEdit(json.dumps(value));edit.setToolTip('JSON value; saved persistently. Restart engine to apply.');form.addRow(key.replace('_',' ').capitalize(),edit);self.setting_fields[key]=edit
        scroll.setWidget(container);layout.addWidget(scroll,1);row=W.QHBoxLayout();layout.addLayout(row);row.addWidget(button('Save settings',self.save_settings,True));row.addWidget(button('Choose data directory',self.choose_data));row.addWidget(button('Inspect storage',self.inspect_storage));row.addWidget(button('Clear thumbnail memory cache',self.clear_cache));row.addWidget(button('Clean automatic art',self.clean_art));self.settings_page=page;self.pages.addWidget(page)
    def clean_art(self):
        answer=W.QMessageBox.question(self,'Review automatic-art cleanup','With exploration stopped, evict unprotected automatic PNGs that exceed the saved art budget/count? Scientific records, bookmarks, protected/manual originals and unknown files are preserved.',W.QMessageBox.Yes|W.QMessageBox.No,W.QMessageBox.No)
        if answer==W.QMessageBox.Yes:
            from .maintenance4 import cleanup
            self.work.submit('cleanup',lambda:cleanup(self.root,True),lambda result:self.notice(json.dumps(result)))
    def clear_cache(self):
        with self.backend.lock:self.backend.thumbnails.clear();self.backend.cache_bytes=0
        self.notice('In-memory thumbnail cache cleared; no discovery or original was deleted.')
    def choose_data(self):
        path=W.QFileDialog.getExistingDirectory(self,'Open exploration data directory',str(self.root))
        if path:
            self.timer.stop()
            def switch():
                if self.work.callbacks:C.QTimer.singleShot(100,switch);return
                self.root=Path(path);self.backend=Backend(self.root);self.path_label.setText(str(self.root));self.generation+=1;self.last_recent=0
                self.export_dir=(self.root.parent/settings.load(self.root)['export_directory']).resolve()
                for key,value in settings.load(self.root).items():self.setting_fields[key].setText(json.dumps(value))
                self.select('Overview');self.refresh_status();self.timer.start();self.notice('Opened '+path+'. Any previous engine keeps running independently.')
            switch()
    def save_settings(self):
        try:c={k:json.loads(v.text()) for k,v in self.setting_fields.items()}
        except ValueError as exc:self.error('Invalid JSON setting: '+str(exc));return
        if c['max_temp']>82:
            answer=W.QMessageBox.warning(self,'Elevated thermal policy','You selected elevated GPU temperatures. Device protections remain enabled; fan/power settings are not changed. Continue with these explicitly chosen limits?',W.QMessageBox.Yes|W.QMessageBox.No,W.QMessageBox.No)
            if answer!=W.QMessageBox.Yes:return
        self.work.submit('settings',lambda:settings.save(self.root,c),lambda _:self.notice('Settings saved for the next process start.'))
    def select(self,name):
        self.page_name=name;self.heading.setText(name)
        for n,b in self.nav.items():b.setChecked(n==name)
        if name=='Overview':page=self.dashboard_page
        elif name in ('Discoveries','Bookmarks','Artworks','Collections'):
            page=self.gallery_page;self.offset=0;self.reload_gallery()
            if name=='Collections':
                def loaded(names):
                    self.collection_filter.blockSignals(True);self.collection_filter.clear();self.collection_filter.addItem('All collections','')
                    for n in names:self.collection_filter.addItem(n,n)
                    self.collection_filter.blockSignals(False)
                self.work.submit('collections',lambda:queries.snapshot(self.root,lambda db:[r[0] for r in db.execute('SELECT name FROM p4_collections ORDER BY name')]),loaded)
        elif name=='Statistics':page=self.statistics_page;self.load_populations()
        elif name=='Shape atlas':page=self.atlas_page;self.load_populations()
        elif name in ('Records','Sessions'):page=self.table_page;self.load_table()
        else:page=self.settings_page
        self.pages.setCurrentWidget(page)
    def closeEvent(self,event):
        self.timer.stop();self.work.pool.clear();event.accept() # never signal/kill the independent engine


def configure(app):
    # Offscreen Qt does not enumerate native Windows fonts. Register the same
    # installed face explicitly so test screenshots represent the real desktop.
    for path in ('C:/Windows/Fonts/segoeui.ttf','C:/Windows/Fonts/segoeuib.ttf'):
        if Path(path).exists():G.QFontDatabase.addApplicationFont(path)
    app.setApplicationName('ImgReborn');app.setFont(G.QFont('Segoe UI',10));app.setStyle('Fusion');app.setStyleSheet(STYLE)


def launch(root):
    app=W.QApplication.instance() or W.QApplication(sys.argv);configure(app)
    window=Window(root);window.show();return app.exec()
