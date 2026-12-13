//! Small 2D geometry types. Coordinates are database units (dbu) unless noted.

pub type Pt = [i32; 2];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl Rect {
    pub const EMPTY: Rect =
        Rect { x0: f64::INFINITY, y0: f64::INFINITY, x1: f64::NEG_INFINITY, y1: f64::NEG_INFINITY };

    pub fn new(x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
        Rect { x0: x0.min(x1), y0: y0.min(y1), x1: x0.max(x1), y1: y0.max(y1) }
    }
    pub fn of_points(pts: &[Pt]) -> Self {
        let mut r = Rect::EMPTY;
        for p in pts {
            r.add(p[0] as f64, p[1] as f64);
        }
        r
    }
    #[inline]
    pub fn add(&mut self, x: f64, y: f64) {
        self.x0 = self.x0.min(x);
        self.y0 = self.y0.min(y);
        self.x1 = self.x1.max(x);
        self.y1 = self.y1.max(y);
    }
    pub fn union(&self, o: &Rect) -> Rect {
        Rect { x0: self.x0.min(o.x0), y0: self.y0.min(o.y0), x1: self.x1.max(o.x1), y1: self.y1.max(o.y1) }
    }
    pub fn intersect(&self, o: &Rect) -> Rect {
        Rect { x0: self.x0.max(o.x0), y0: self.y0.max(o.y0), x1: self.x1.min(o.x1), y1: self.y1.min(o.y1) }
    }
    pub fn is_empty(&self) -> bool {
        self.x1 < self.x0 || self.y1 < self.y0
    }
    #[inline]
    pub fn touches(&self, o: &Rect) -> bool {
        self.x0 <= o.x1 && o.x0 <= self.x1 && self.y0 <= o.y1 && o.y0 <= self.y1
    }
    /// Do the interiors intersect? Shapes that only share an edge do not.
    #[inline]
    pub fn overlaps(&self, o: &Rect) -> bool {
        self.x0 < o.x1 && o.x0 < self.x1 && self.y0 < o.y1 && o.y0 < self.y1
    }
    pub fn w(&self) -> f64 {
        (self.x1 - self.x0).max(0.0)
    }
    pub fn h(&self) -> f64 {
        (self.y1 - self.y0).max(0.0)
    }
    pub fn area(&self) -> f64 {
        self.w() * self.h()
    }
    pub fn center(&self) -> (f64, f64) {
        ((self.x0 + self.x1) * 0.5, (self.y0 + self.y1) * 0.5)
    }
    pub fn inflate(&self, d: f64) -> Rect {
        Rect { x0: self.x0 - d, y0: self.y0 - d, x1: self.x1 + d, y1: self.y1 + d }
    }
    pub fn scale(&self, k: f64) -> Rect {
        Rect { x0: self.x0 * k, y0: self.y0 * k, x1: self.x1 * k, y1: self.y1 * k }
    }
}

/// Affine transform: `x' = a x + b y + tx`, `y' = c x + d y + ty`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Xf {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub tx: f64,
    pub ty: f64,
}

impl Xf {
    pub const ID: Xf = Xf { a: 1.0, b: 0.0, c: 0.0, d: 1.0, tx: 0.0, ty: 0.0 };

    /// GDSII order: mirror about the x axis, magnify, rotate counter-clockwise, translate.
    pub fn gds(tx: f64, ty: f64, mirror: bool, mag: f64, angle_deg: f64) -> Xf {
        let q = angle_deg.rem_euclid(360.0);
        let (s, c) = if q == 0.0 {
            (0.0, 1.0)
        } else if q == 90.0 {
            (1.0, 0.0)
        } else if q == 180.0 {
            (0.0, -1.0)
        } else if q == 270.0 {
            (-1.0, 0.0)
        } else {
            q.to_radians().sin_cos()
        };
        let m = if mirror { -1.0 } else { 1.0 };
        Xf { a: mag * c, b: -mag * s * m, c: mag * s, d: mag * c * m, tx, ty }
    }
    #[inline]
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        (self.a * x + self.b * y + self.tx, self.c * x + self.d * y + self.ty)
    }
    /// `self ∘ o`: apply `o` first.
    pub fn mul(&self, o: &Xf) -> Xf {
        let (tx, ty) = self.apply(o.tx, o.ty);
        Xf {
            a: self.a * o.a + self.b * o.c,
            b: self.a * o.b + self.b * o.d,
            c: self.c * o.a + self.d * o.c,
            d: self.c * o.b + self.d * o.d,
            tx,
            ty,
        }
    }
    pub fn shifted(&self, dx: f64, dy: f64) -> Xf {
        Xf { tx: self.tx + dx, ty: self.ty + dy, ..*self }
    }
    pub fn det(&self) -> f64 {
        self.a * self.d - self.b * self.c
    }
    pub fn inv(&self) -> Xf {
        let k = 1.0 / self.det();
        let (a, b, c, d) = (self.d * k, -self.b * k, -self.c * k, self.a * k);
        Xf { a, b, c, d, tx: -(a * self.tx + b * self.ty), ty: -(c * self.tx + d * self.ty) }
    }
    /// Bounding box of the transformed rectangle.
    #[inline]
    pub fn rect(&self, r: &Rect) -> Rect {
        if r.is_empty() {
            return *r;
        }
        let (cx, cy) = self.apply((r.x0 + r.x1) * 0.5, (r.y0 + r.y1) * 0.5);
        let (hx, hy) = ((r.x1 - r.x0) * 0.5, (r.y1 - r.y0) * 0.5);
        let ex = self.a.abs() * hx + self.b.abs() * hy;
        let ey = self.c.abs() * hx + self.d.abs() * hy;
        Rect { x0: cx - ex, y0: cy - ey, x1: cx + ex, y1: cy + ey }
    }
}

/// Twice the signed area (positive when counter-clockwise).
pub fn signed_area2(p: &[Pt]) -> f64 {
    let n = p.len();
    let mut s = 0.0;
    for i in 0..n {
        let (a, b) = (p[i], p[(i + 1) % n]);
        s += a[0] as f64 * b[1] as f64 - b[0] as f64 * a[1] as f64;
    }
    s
}

pub fn point_in_poly(p: &[Pt], x: f64, y: f64) -> bool {
    let mut inside = false;
    let n = p.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (p[i][0] as f64, p[i][1] as f64);
        let (xj, yj) = (p[j][0] as f64, p[j][1] as f64);
        if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi {
            inside = !inside;
        }
        j = i;
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transform_order() {
        // Mirror about x, rotate 90 degrees, move: (1,2) -> (1,-2) -> (2,1) -> (12,21)
        let t = Xf::gds(10.0, 20.0, true, 1.0, 90.0);
        assert_eq!(t.apply(1.0, 2.0), (12.0, 21.0));
        let u = Xf::gds(5.0, 0.0, false, 2.0, 180.0);
        let (x, y) = t.apply(3.0, 4.0);
        assert_eq!(u.mul(&t).apply(3.0, 4.0), u.apply(x, y));
        assert_eq!(t.rect(&Rect::new(0.0, 0.0, 1.0, 2.0)), Rect::new(10.0, 20.0, 12.0, 21.0));
    }
}
