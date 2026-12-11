"""Digital geometry. Exact lattice quantities and heuristic shape labels are distinct."""
from functools import lru_cache
import hashlib
import math
import numpy as np

VERSION='digital-geometry-v1'


def shape_key(points):
    points=tuple(sorted((int(x),int(y)) for x,y in points))
    mx=min(p[0] for p in points);my=min(p[1] for p in points)
    return tuple((x-mx,y-my) for x,y in points)


def variants(points):
    return tuple(sorted({shape_key(((sx*(y if swap else x),sy*(x if swap else y)) for x,y in points))
                         for swap in (False,True) for sx,sy in ((1,1),(1,-1),(-1,1),(-1,-1))}))


def identity(points):
    return hashlib.sha256(';'.join('{},{}'.format(x,y) for x,y in points).encode()).hexdigest()


def holes(mask):
    # Foreground four-connected, background eight-connected to avoid diagonal-hole artifacts.
    m=np.pad(mask,1,constant_values=False);seen=np.zeros(m.shape,bool);count=0
    for y,x in zip(*np.where(~m)):
        if seen[y,x]:continue
        stack=[(int(y),int(x))];seen[y,x]=True;outside=False
        while stack:
            yy,xx=stack.pop();outside|=yy==0 or xx==0 or yy==m.shape[0]-1 or xx==m.shape[1]-1
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    ny,nx=yy+dy,xx+dx
                    if 0<=ny<m.shape[0] and 0<=nx<m.shape[1] and not m[ny,nx] and not seen[ny,nx]:
                        seen[ny,nx]=True;stack.append((ny,nx))
        if not outside:count+=1
    return count


@lru_cache(maxsize=16384)
def exact_shape(points,canonical_limit=128,bbox_limit=16384):
    """Translation-invariant cached analysis; no colour data enters the cache."""
    n=len(points);w=max(x for x,y in points)+1;h=max(y for x,y in points)+1
    original={(2*x-(w-1),2*y-(h-1)) for x,y in points}
    transformations=[{(sx*(y if swap else x),sy*(x if swap else y)) for x,y in original}
                     for swap,sx,sy in [(False,-1,1),(False,1,-1),(True,1,1),(True,-1,-1),
                                        (True,-1,1),(False,-1,-1),(True,1,-1)]]
    scores=[len(original&t)/n for t in transformations]
    reflection=max(scores[:4]);rotation180=scores[5];rotation90=min(scores[4],scores[6])
    result=dict(reflection_symmetry=reflection,rotation_180=rotation180,rotation_90=rotation90,
                symmetry=max(reflection,rotation180),fixed_id=None,canonical_id=None,
                hole_count=None,euler_characteristic=None,radial_consistency=None,angular_coverage=None,
                disk_template_iou=None,ring_template_iou=None,regularity=None,period=None,
                advanced_complete=w*h<=bbox_limit,advanced_policy='exact membership, bounded bbox; no sampling')
    if n<=canonical_limit:
        all_variants=variants(points);canonical=all_variants[0]
        result.update(fixed_id=identity(points),canonical_id=identity(canonical),orientations=len(all_variants))
    if w*h>bbox_limit:return result
    mask=np.zeros((h,w),bool)
    for x,y in points:mask[y,x]=True
    hole_count=holes(mask);result.update(hole_count=hole_count,euler_characteristic=1-hole_count)
    pset=set(points);boundary=np.array([(x,y) for x,y in points if any((x+dx,y+dy) not in pset for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)))],float)
    centroid=np.mean(np.array(points,float),axis=0);radius=np.linalg.norm(boundary-centroid,axis=1)
    radial=max(0.,1-float(radius.std())/max(float(radius.mean()),1e-12))
    angles=np.arctan2(boundary[:,1]-centroid[1],boundary[:,0]-centroid[0])
    angular_bins=8 if max(w,h)<=7 else 16
    angular=len(set(np.floor((angles+math.pi)/(2*math.pi)*angular_bins+1e-10).astype(int)%angular_bins))/angular_bins
    pad=math.ceil(max(w,h)/2)+2
    extended=np.pad(mask,pad)
    yy,xx=np.indices(extended.shape);distance=np.hypot(xx-pad-(w-1)/2,yy-pad-(h-1)/2)
    disk=ring=0.0
    for outer in np.linspace(max(.5,float(distance[extended].max())-.75),float(distance[extended].max())+.75,7):
        template=distance<=outer
        disk=max(disk,float((extended&template).sum())/max(1,int((extended|template).sum())))
        if hole_count:
            inner_base=float(distance[extended].min())
            for inner in (max(0,inner_base-.75),max(0,inner_base-.25),inner_base+.25):
                template=(distance<=outer)&(distance>=inner)
                ring=max(ring,float((extended&template).sum())/max(1,int((extended|template).sum())))
    regularity=0.;period=None
    if n>=8:
        for axis in (0,1):
            a=mask if axis==1 else mask.T
            if not np.any(a.sum(axis=0)!=a.sum(axis=0)[0]):continue
            for shift in range(2,min(a.shape[1]//2,16)+1):
                left,right=a[:,:-shift],a[:,shift:];den=int((left|right).sum())
                score=float((left&right).sum())/den if den else 0
                if score>regularity:regularity=score;period=[axis,shift]
    result.update(radial_consistency=radial,angular_coverage=angular,angular_bins=angular_bins,disk_template_iou=disk,
                  ring_template_iou=ring,regularity=regularity,period=period)
    return result


def describe(raw,points,width,canonical_limit=128,bbox_limit=16384):
    a=[int(x) for x in raw];n=a[0];x0,x1,y0,y1=a[1:5];w=x1-x0+1;h=y1-y0+1
    vx=(n*a[7]-a[5]*a[5])/(n*n);vy=(n*a[8]-a[6]*a[6])/(n*n);cov=(n*a[9]-a[5]*a[6])/(n*n)
    disc=math.hypot(vx-vy,2*cov);major=max(0,(vx+vy+disc)/2);minor=max(0,(vx+vy-disc)/2)
    angle=.5*math.atan2(2*cov,vx-vy)
    variance=[max(0,(n*a[21+c]-a[18+c]*a[18+c])/(n*n)) for c in range(3)]
    ranges=[a[15+c]-a[12+c] for c in range(3)]
    result=dict(origin=a[29],area=n,box=[x0,y0,w,h],aspect_ratio=w/h,aspect_balance=min(w,h)/max(w,h),
        centroid=[a[5]/n,a[6]/n],perimeter=a[10],boundary_pixels=a[11],bbox_fill=n/(w*h),rectangularity=n/(w*h),
        covariance=[vx,vy,cov],principal_variances=[major,minor],principal_angle_radians=angle,
        integer_coordinate_moments=a[5:10],integer_colour_moments=a[18:24],
        principal_axes=[[math.cos(angle),math.sin(angle)],[-math.sin(angle),math.cos(angle)]],
        elongation=math.sqrt((major+1/12)/(minor+1/12)),linearity=1-minor/major if major else 0,
        circularity=4*math.pi*n/(a[10]*a[10]) if a[10] else 0,
        rgb_min=a[12:15],rgb_max=a[15:18],rgb_ranges=ranges,max_rgb_range=max(ranges),
        rgb_variance=variance,mean_colour_variance=sum(variance)/3,exact_uniform=max(ranges)==0,
        mean_internal_l1_gradient=a[24]/a[25] if a[25] else 0,max_internal_neighbor_difference=a[26],
        fixed_id=None,canonical_id=None,hole_count=None,euler_characteristic=None,symmetry=None,
        radial_consistency=None,angular_coverage=None,advanced_complete=False,
        geometry_version=VERSION,connectivity=4,advanced_policy='not evaluated: component exceeds exact point limit')
    if points is not None:
        normalized=shape_key(((int(i)%width,int(i)//width) for i in points))
        result.update(exact_shape(normalized,canonical_limit,bbox_limit))
        if n<=canonical_limit:result['fixed_shape']=normalized
    result['canonical_complete']=result['canonical_id'] is not None
    if n==w*h:
        result.update(symmetry=1.,reflection_symmetry=1.,rotation_180=1.,hole_count=0,euler_characteristic=1)
    categories=[]
    if n>=4 and result['linearity']>=.96:categories.append('line')
    if min(w,h)>=2 and n==w*h:categories.append('square' if w==h else 'rectangle')
    if result['advanced_complete']:
        if result['hole_count'] and result['hole_count']>=1:categories.append('hollow')
        if w%2 and h%2 and w>=3 and h>=3 and n==w+h-1 and points is not None:
            if all(x==w//2 or y==h//2 for x,y in normalized):categories.append('cross')
        if n>=13 and min(w,h)>=5 and result['bbox_fill']<.95 and result['aspect_balance']>=.65 and result['angular_coverage']>=.75:
            if result['hole_count']==0 and result['disk_template_iou']>=.84 and result['radial_consistency']>=.70 and result['circularity']>=.25:categories.append('disk')
            if result['hole_count']==1 and result['ring_template_iou']>=.80 and result['radial_consistency']>=.45 and result['perimeter']>2*(w+h):categories.append('ring')
        if result['regularity'] is not None and result['regularity']>=.95:categories.append('regular')
    if n>=5 and result['symmetry'] is not None:
        if result['symmetry']>=1-1e-12:categories.append('symmetric')
        elif result['symmetry']>=.90:categories.append('approximately_symmetric')
    if not categories:categories=['irregular' if result['advanced_complete'] else 'unclassified']
    quality=max(result['linearity'] if 'line' in categories else 0,result['bbox_fill'] if any(c in categories for c in ('square','rectangle')) else 0,
                result.get('disk_template_iou') or 0,result.get('ring_template_iou') or 0,
                result.get('symmetry') or 0,result.get('regularity') or 0)
    size_weight=1-math.exp(-n/12)
    coherence=1-result['max_rgb_range']/255;smoothness=1-result['max_internal_neighbor_difference']/255
    result.update(categories=categories,geometric_order=quality,geometric_significance=quality*math.log1p(n),
                  artistic_score=min(1.,quality*size_weight*(coherence+smoothness)/2),
                  artistic_method='heuristic order, area saturation, whole-colour coherence and local smoothness; not beauty or probability')
    return result
