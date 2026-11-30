"""Validate a coarse VLM floor polygon; never synthesize a contour from a box."""
MIN_PATH_AREA=0.04


def floor_polygon(points):
    # Explicitly closed rings are equivalent to an implicit final closing edge.
    if isinstance(points,list) and len(points)>1 and points[0]==points[-1]:points=points[:-1]
    if not isinstance(points,list) or not 4<=len(points)<=8:
        raise ValueError('Path needs 4 to 8 boundary vertices')
    for p in points:
        if not isinstance(p,list) or len(p)!=2 or any(type(v) is not int or not 0<=v<=1000 for v in p):
            raise ValueError('Invalid path vertex')
    if len({tuple(p) for p in points})!=len(points):raise ValueError('Repeated path vertex')
    def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    def on(a,b,p):return cross(a,b,p)==0 and min(a[0],b[0])<=p[0]<=max(a[0],b[0]) and min(a[1],b[1])<=p[1]<=max(a[1],b[1])
    def intersects(a,b,c,d):
        ab1,ab2=cross(a,b,c),cross(a,b,d);cd1,cd2=cross(c,d,a),cross(c,d,b)
        return ab1*ab2<0 and cd1*cd2<0 or on(a,b,c) or on(a,b,d) or on(c,d,a) or on(c,d,b)
    n=len(points)
    for i in range(n):
        for j in range(i+1,n):
            if j==i+1 or (i==0 and j==n-1):continue
            if intersects(points[i],points[(i+1)%n],points[j],points[(j+1)%n]):
                raise ValueError('Path polygon crosses or touches itself')
    products=[points[i][0]*points[(i+1)%n][1]-points[(i+1)%n][0]*points[i][1] for i in range(n)]
    twice_area=sum(products)
    if not twice_area:raise ValueError('Zero-area path polygon')
    area=abs(twice_area)/2_000_000
    center=[sum((points[i][axis]+points[(i+1)%n][axis])*products[i] for i in range(n))/(3*twice_area*1000) for axis in (0,1)]
    xs,ys=zip(*points)
    return {'polygon_1000':[p[:] for p in points],
            'polygon_normalized':[[v/1000 for v in p] for p in points],
            'polygon_area_fraction':area,'polygon_center_uv':center,
            'bbox_1000':[min(xs),min(ys),max(xs),max(ys)]}
