use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const EPSILON: f64 = 1e-4;
const MAX_COLOR_VALUE: f64 = 255.0;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Vec3 {
    x: f64,
    y: f64,
    z: f64,
}

impl Vec3 {
    fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    fn zero() -> Self {
        Self::new(0.0, 0.0, 0.0)
    }

    fn one() -> Self {
        Self::new(1.0, 1.0, 1.0)
    }

    fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    fn cross(self, other: Self) -> Self {
        Self::new(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )
    }

    fn length(self) -> f64 {
        self.dot(self).sqrt()
    }

    fn normalize(self) -> Self {
        let len = self.length();
        if len < EPSILON {
            Self::zero()
        } else {
            self / len
        }
    }

    fn clamp(self, min: f64, max: f64) -> Self {
        Self::new(
            self.x.min(max).max(min),
            self.y.min(max).max(min),
            self.z.min(max).max(min),
        )
    }

    fn hadamard(self, other: Self) -> Self {
        Self::new(self.x * other.x, self.y * other.y, self.z * other.z)
    }

    fn powf(self, value: f64) -> Self {
        Self::new(self.x.powf(value), self.y.powf(value), self.z.powf(value))
    }
}

use std::ops::{Add, AddAssign, Div, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign};

impl Add for Vec3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for Vec3 {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl SubAssign for Vec3 {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl MulAssign<f64> for Vec3 {
    fn mul_assign(&mut self, rhs: f64) {
        self.x *= rhs;
        self.y *= rhs;
        self.z *= rhs;
    }
}

impl Mul for Vec3 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.x * rhs.x, self.y * rhs.y, self.z * rhs.z)
    }
}

impl Div<f64> for Vec3 {
    type Output = Self;
    fn div(self, rhs: f64) -> Self {
        Self::new(self.x / rhs, self.y / rhs, self.z / rhs)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

impl Index<usize> for Vec3 {
    type Output = f64;
    fn index(&self, index: usize) -> &Self::Output {
        match index {
            0 => &self.x,
            1 => &self.y,
            2 => &self.z,
            _ => panic!("index out of bounds"),
        }
    }
}

impl IndexMut<usize> for Vec3 {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        match index {
            0 => &mut self.x,
            1 => &mut self.y,
            2 => &mut self.z,
            _ => panic!("index out of bounds"),
        }
    }
}

type Color = Vec3;

#[derive(Debug, Clone, Copy)]
struct Ray {
    origin: Vec3,
    direction: Vec3,
}

impl Ray {
    fn new(origin: Vec3, direction: Vec3) -> Self {
        Self {
            origin,
            direction: direction.normalize(),
        }
    }

    fn at(&self, t: f64) -> Vec3 {
        self.origin + self.direction * t
    }
}

#[derive(Debug, Clone, Copy)]
struct Mat3 {
    columns: [Vec3; 3],
}

impl Mat3 {
    fn identity() -> Self {
        Self {
            columns: [
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
            ],
        }
    }

    fn from_euler(yaw: f64, pitch: f64, roll: f64) -> Self {
        let cy = yaw.cos();
        let sy = yaw.sin();
        let cp = pitch.cos();
        let sp = pitch.sin();
        let cr = roll.cos();
        let sr = roll.sin();

        let col0 = Vec3::new(cy * cr + sy * sp * sr, cp * sr, -sy * cr + cy * sp * sr);
        let col1 = Vec3::new(-cy * sr + sy * sp * cr, cp * cr, sr * sy + cy * sp * cr);
        let col2 = Vec3::new(sy * cp, -sp, cy * cp);

        Self {
            columns: [col0, col1, col2],
        }
    }

    fn transpose(&self) -> Self {
        let c0 = self.columns[0];
        let c1 = self.columns[1];
        let c2 = self.columns[2];

        Self {
            columns: [
                Vec3::new(c0.x, c1.x, c2.x),
                Vec3::new(c0.y, c1.y, c2.y),
                Vec3::new(c0.z, c1.z, c2.z),
            ],
        }
    }

    fn mul_vec3(&self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.columns[0].x * v.x + self.columns[1].x * v.y + self.columns[2].x * v.z,
            self.columns[0].y * v.x + self.columns[1].y * v.y + self.columns[2].y * v.z,
            self.columns[0].z * v.x + self.columns[1].z * v.y + self.columns[2].z * v.z,
        )
    }
}

#[derive(Clone)]
struct TextureImage {
    width: usize,
    height: usize,
    pixels: Vec<Color>,
}

impl TextureImage {
    fn from_ppm(path: &Path) -> Result<Self, String> {
        let data = fs::read(path).map_err(|err| format!("{}", err))?;
        if data.len() < 3 {
            return Err(format!(
                "El archivo '{}' está vacío o corrupto",
                path.display()
            ));
        }

        let mut cursor = 0usize;
        let mut next_token = |bytes: &[u8]| -> Option<String> {
            while cursor < bytes.len() {
                if bytes[cursor].is_ascii_whitespace() {
                    cursor += 1;
                    continue;
                }
                if bytes[cursor] == b'#' {
                    while cursor < bytes.len() && bytes[cursor] != b'\n' {
                        cursor += 1;
                    }
                    continue;
                }
                break;
            }

            if cursor >= bytes.len() {
                return None;
            }

            let start = cursor;
            while cursor < bytes.len()
                && !bytes[cursor].is_ascii_whitespace()
                && bytes[cursor] != b'#'
            {
                cursor += 1;
            }
            Some(String::from_utf8_lossy(&bytes[start..cursor]).to_string())
        };

        let magic = next_token(&data)
            .ok_or_else(|| format!("El archivo '{}' carece de encabezado", path.display()))?;
        if magic != "P3" && magic != "P6" {
            return Err(format!(
                "Formato de PPM no soportado en '{}'. Se esperaban P3 o P6",
                path.display()
            ));
        }

        let width: usize = next_token(&data)
            .ok_or_else(|| format!("Ancho faltante en '{}'", path.display()))?
            .parse()
            .map_err(|_| format!("Ancho inválido en '{}'", path.display()))?;
        let height: usize = next_token(&data)
            .ok_or_else(|| format!("Alto faltante en '{}'", path.display()))?
            .parse()
            .map_err(|_| format!("Alto inválido en '{}'", path.display()))?;
        let max_value: f64 = next_token(&data)
            .ok_or_else(|| format!("Valor máximo faltante en '{}'", path.display()))?
            .parse()
            .map_err(|_| format!("Valor máximo inválido en '{}'", path.display()))?;

        if max_value <= 0.0 {
            return Err(format!("Valor máximo inválido en '{}'", path.display()));
        }

        let mut pixels = Vec::with_capacity(width * height);

        if magic == "P3" {
            for _ in 0..(width * height) {
                let r: f64 = next_token(&data)
                    .ok_or_else(|| format!("Falta componente R en '{}'", path.display()))?
                    .parse()
                    .map_err(|_| format!("Valor R inválido en '{}'", path.display()))?;
                let g: f64 = next_token(&data)
                    .ok_or_else(|| format!("Falta componente G en '{}'", path.display()))?
                    .parse()
                    .map_err(|_| format!("Valor G inválido en '{}'", path.display()))?;
                let b: f64 = next_token(&data)
                    .ok_or_else(|| format!("Falta componente B en '{}'", path.display()))?
                    .parse()
                    .map_err(|_| format!("Valor B inválido en '{}'", path.display()))?;
                pixels.push(Vec3::new(r / max_value, g / max_value, b / max_value));
            }
        } else {
            if cursor < data.len() && data[cursor].is_ascii_whitespace() {
                // Consumir el espacio en blanco que separa encabezado y datos binarios
                while cursor < data.len() && data[cursor].is_ascii_whitespace() {
                    cursor += 1;
                }
            }

            let expected = width * height * 3;
            if data.len() < cursor + expected {
                return Err(format!("Datos insuficientes en '{}'", path.display()));
            }

            for chunk in data[cursor..cursor + expected].chunks_exact(3) {
                let r = chunk[0] as f64 / max_value;
                let g = chunk[1] as f64 / max_value;
                let b = chunk[2] as f64 / max_value;
                pixels.push(Vec3::new(r, g, b));
            }
        }

        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    fn sample(&self, u: f64, v: f64) -> Color {
        let uu = wrap(u) * (self.width as f64 - 1.0);
        let vv = wrap(1.0 - v) * (self.height as f64 - 1.0);
        let x = uu.round().clamp(0.0, (self.width - 1) as f64) as usize;
        let y = vv.round().clamp(0.0, (self.height - 1) as f64) as usize;
        self.pixels[y * self.width + x]
    }
}

#[derive(Clone)]
enum Texture {
    Image {
        name: String,
        data: TextureImage,
    },
    Checker {
        name: String,
        color_a: Color,
        color_b: Color,
        scale: f64,
    },
    Marble {
        name: String,
        tint: Color,
        frequency: f64,
    },
    Gradient {
        name: String,
        top: Color,
        bottom: Color,
    },
    Spiral {
        name: String,
        inner: Color,
        outer: Color,
        turns: f64,
    },
}

impl Texture {
    fn sample(&self, u: f64, v: f64, world: Vec3) -> Color {
        match self {
            Texture::Image { data, .. } => data.sample(u, v),
            Texture::Checker {
                color_a,
                color_b,
                scale,
                ..
            } => {
                let s = (world.x * scale).floor() as i32
                    + (world.y * scale).floor() as i32
                    + (world.z * scale).floor() as i32;
                if s % 2 == 0 { *color_a } else { *color_b }
            }
            Texture::Marble {
                tint, frequency, ..
            } => {
                let noise = ((world.x + world.z) * frequency + (world.y * 0.5).sin()).sin();
                let intensity = 0.5 + 0.5 * noise;
                *tint * intensity
            }
            Texture::Gradient { top, bottom, .. } => {
                let t = (world.y + 5.0) / 10.0;
                *bottom * (1.0 - t) + *top * t
            }
            Texture::Spiral {
                inner,
                outer,
                turns,
                ..
            } => {
                let angle = world.z.atan2(world.x);
                let radius = (world.x * world.x + world.z * world.z).sqrt();
                let pattern = ((angle + radius * turns) * 4.0).sin();
                if pattern > 0.0 { *outer } else { *inner }
            }
        }
    }

    fn name(&self) -> &str {
        match self {
            Texture::Image { name, .. } => name,
            Texture::Checker { name, .. } => name,
            Texture::Marble { name, .. } => name,
            Texture::Gradient { name, .. } => name,
            Texture::Spiral { name, .. } => name,
        }
    }

    fn from_file_or(path: &str, fallback: Texture) -> Texture {
        let path_obj = Path::new(path);
        match TextureImage::from_ppm(path_obj) {
            Ok(data) => Texture::Image {
                name: path.to_string(),
                data,
            },
            Err(err) => {
                eprintln!(
                    "Advertencia: {}. Se usará la textura procedimental '{}'",
                    err,
                    fallback.name()
                );
                fallback
            }
        }
    }
}

#[derive(Clone)]
struct Material {
    name: String,
    texture: Texture,
    albedo: f64,
    specular: f64,
    shininess: f64,
    transparency: f64,
    reflectivity: f64,
    refractive_index: f64,
}

#[derive(Clone)]
struct Light {
    position: Vec3,
    color: Color,
    intensity: f64,
}

#[derive(Clone)]
struct HitRecord {
    distance: f64,
    point: Vec3,
    normal: Vec3,
    uv: (f64, f64),
    material_index: usize,
    inside: bool,
}

#[derive(Clone)]
struct Cube {
    center: Vec3,
    half_size: Vec3,
    rotation: Mat3,
    material_index: usize,
}

impl Cube {
    fn intersect(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<HitRecord> {
        let inv_rot = self.rotation.transpose();
        let local_origin = inv_rot.mul_vec3(ray.origin - self.center);
        let local_dir = inv_rot.mul_vec3(ray.direction);

        let half = self.half_size;
        let mut t0 = t_min;
        let mut t1 = t_max;
        let mut hit_normal_local = Vec3::zero();
        let mut hit_face_axis = 0;
        for axis in 0..3 {
            let origin_component = local_origin[axis];
            let direction_component = local_dir[axis];
            let min_bound = -half[axis];
            let max_bound = half[axis];

            if direction_component.abs() < EPSILON {
                if origin_component < min_bound || origin_component > max_bound {
                    return None;
                }
            } else {
                let inv_d = 1.0 / direction_component;
                let mut t_axis_min = (min_bound - origin_component) * inv_d;
                let mut t_axis_max = (max_bound - origin_component) * inv_d;
                let mut axis_normal_min = Vec3::zero();
                let mut axis_normal_max = Vec3::zero();

                axis_normal_min[axis] = -1.0;
                axis_normal_max[axis] = 1.0;

                if t_axis_min > t_axis_max {
                    std::mem::swap(&mut t_axis_min, &mut t_axis_max);
                    std::mem::swap(&mut axis_normal_min, &mut axis_normal_max);
                }

                if t_axis_min > t0 {
                    t0 = t_axis_min;
                    hit_normal_local = axis_normal_min;
                    hit_face_axis = axis;
                }

                if t_axis_max < t1 {
                    t1 = t_axis_max;
                }

                if t1 <= t0 {
                    return None;
                }
            }
        }

        let hit_distance = if t0 > EPSILON { t0 } else { t1 };
        if hit_distance < t_min || hit_distance > t_max {
            return None;
        }

        let local_hit_point = local_origin + local_dir * hit_distance;
        let mut normal_local = hit_normal_local;
        if hit_distance == t1 {
            normal_local = -hit_normal_local;
        }

        let mut u = 0.0;
        let mut v = 0.0;
        match hit_face_axis {
            0 => {
                u = (local_hit_point.z / (half.z * 2.0)) + 0.5;
                v = (local_hit_point.y / (half.y * 2.0)) + 0.5;
            }
            1 => {
                u = (local_hit_point.x / (half.x * 2.0)) + 0.5;
                v = (local_hit_point.z / (half.z * 2.0)) + 0.5;
            }
            2 => {
                u = (local_hit_point.x / (half.x * 2.0)) + 0.5;
                v = (local_hit_point.y / (half.y * 2.0)) + 0.5;
            }
            _ => {}
        }

        let mut world_normal = self.rotation.mul_vec3(normal_local).normalize();
        let world_point = ray.at(hit_distance);
        let inside = world_normal.dot(ray.direction) > 0.0;
        if inside {
            world_normal = -world_normal;
        }

        Some(HitRecord {
            distance: hit_distance,
            point: world_point,
            normal: world_normal.normalize(),
            uv: (u, v),
            material_index: self.material_index,
            inside,
        })
    }
}

#[derive(Clone)]
struct Skybox {
    faces: [Texture; 6],
}

impl Skybox {
    fn sample(&self, direction: Vec3) -> Color {
        let dir = direction.normalize();
        let abs_x = dir.x.abs();
        let abs_y = dir.y.abs();
        let abs_z = dir.z.abs();
        let (face_index, uc, vc) = if abs_x >= abs_y && abs_x >= abs_z {
            if dir.x > 0.0 {
                (0, -dir.z / abs_x, dir.y / abs_x)
            } else {
                (1, dir.z / abs_x, dir.y / abs_x)
            }
        } else if abs_y >= abs_x && abs_y >= abs_z {
            if dir.y > 0.0 {
                (2, dir.x / abs_y, -dir.z / abs_y)
            } else {
                (3, dir.x / abs_y, dir.z / abs_y)
            }
        } else if dir.z > 0.0 {
            (4, dir.x / abs_z, dir.y / abs_z)
        } else {
            (5, -dir.x / abs_z, dir.y / abs_z)
        };
        let u = 0.5 * (uc + 1.0);
        let v = 0.5 * (vc + 1.0);
        self.faces[face_index].sample(u, v, Vec3::zero())
    }
}

#[derive(Clone)]
struct Scene {
    materials: Vec<Material>,
    cubes: Vec<Cube>,
    lights: Vec<Light>,
    skybox: Skybox,
    ambient: Color,
}

impl Scene {
    fn closest_hit(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<HitRecord> {
        let mut closest: Option<HitRecord> = None;
        let mut closest_distance = t_max;
        for cube in &self.cubes {
            if let Some(hit) = cube.intersect(ray, t_min, closest_distance) {
                closest_distance = hit.distance;
                closest = Some(hit);
            }
        }
        closest
    }

    fn is_in_shadow(&self, origin: Vec3, direction: Vec3, max_distance: f64) -> bool {
        let shadow_ray = Ray::new(origin + direction * EPSILON * 2.0, direction);
        for cube in &self.cubes {
            if let Some(hit) = cube.intersect(&shadow_ray, EPSILON, max_distance) {
                if hit.distance < max_distance {
                    return true;
                }
            }
        }
        false
    }
}

#[derive(Clone)]
struct Camera {
    origin: Vec3,
    lower_left_corner: Vec3,
    horizontal: Vec3,
    vertical: Vec3,
}

impl Camera {
    fn new(position: Vec3, target: Vec3, up: Vec3, fov_deg: f64, aspect_ratio: f64) -> Self {
        let theta = fov_deg.to_radians();
        let half_height = (theta / 2.0).tan();
        let half_width = aspect_ratio * half_height;

        let w = (position - target).normalize();
        let u = up.cross(w).normalize();
        let v = w.cross(u);

        let lower_left_corner = position - u * half_width - v * half_height - w;
        let horizontal = u * (half_width * 2.0);
        let vertical = v * (half_height * 2.0);

        Self {
            origin: position,
            lower_left_corner,
            horizontal,
            vertical,
        }
    }

    fn get_ray(&self, s: f64, t: f64) -> Ray {
        Ray::new(
            self.origin,
            (self.lower_left_corner + self.horizontal * s + self.vertical * t - self.origin)
                .normalize(),
        )
    }
}

struct Renderer {
    width: usize,
    height: usize,
    max_bounces: u32,
}

impl Renderer {
    fn render(&self, scene: &Scene, camera: &Camera) -> Vec<Color> {
        let mut pixels = Vec::with_capacity(self.width * self.height);
        let start = Instant::now();
        for y in 0..self.height {
            for x in 0..self.width {
                let u = (x as f64 + 0.5) / self.width as f64;
                let v = (y as f64 + 0.5) / self.height as f64;
                let ray = camera.get_ray(u, v);
                let color = self.trace(scene, &ray, 0);
                pixels.push(color);
            }
        }
        let elapsed = start.elapsed();
        println!(
            "Frame renderizado en {:.2}s para resolución {}x{}",
            elapsed.as_secs_f64(),
            self.width,
            self.height
        );
        pixels
    }

    fn trace(&self, scene: &Scene, ray: &Ray, depth: u32) -> Color {
        if depth >= self.max_bounces {
            return scene.skybox.sample(ray.direction);
        }
        if let Some(hit) = scene.closest_hit(ray, EPSILON, f64::INFINITY) {
            self.shade(scene, ray, &hit, depth)
        } else {
            scene.skybox.sample(ray.direction)
        }
    }

    fn shade(&self, scene: &Scene, ray: &Ray, hit: &HitRecord, depth: u32) -> Color {
        let material = &scene.materials[hit.material_index];
        let _material_label = &material.name;
        let base_color = material.texture.sample(hit.uv.0, hit.uv.1, hit.point);
        let mut result = scene.ambient.hadamard(base_color) * material.albedo;

        for light in &scene.lights {
            let to_light = light.position - hit.point;
            let distance_squared = to_light.dot(to_light);
            let distance = distance_squared.sqrt();
            let light_dir = to_light / distance;

            if scene.is_in_shadow(hit.point, light_dir, distance) {
                continue;
            }

            let ndotl = hit.normal.dot(light_dir).max(0.0);
            let diffuse = base_color * material.albedo * ndotl * light.intensity;

            let view_dir = (-ray.direction).normalize();
            let reflect_dir = reflect(-light_dir, hit.normal);
            let spec_angle = view_dir.dot(reflect_dir).max(0.0);
            let specular = Color::one()
                * material.specular
                * spec_angle.powf(material.shininess)
                * light.intensity;

            result += diffuse + specular.hadamard(light.color);
        }
        let mut final_color = result;

        if material.reflectivity > 0.0 {
            let reflection_dir = reflect(ray.direction, hit.normal).normalize();
            let reflection_ray = Ray::new(hit.point + hit.normal * EPSILON * 2.0, reflection_dir);
            let reflected_color = self.trace(scene, &reflection_ray, depth + 1);
            final_color = final_color * (1.0 - material.reflectivity)
                + reflected_color * material.reflectivity;
        }

        if material.transparency > 0.0 {
            let eta = if hit.inside {
                material.refractive_index
            } else {
                1.0 / material.refractive_index
            };
            if let Some(refracted_dir) = refract(ray.direction, hit.normal, eta) {
                let transmission_origin = hit.point - hit.normal * EPSILON * 2.0;
                let refracted_ray = Ray::new(transmission_origin, refracted_dir.normalize());
                let refracted_color = self.trace(scene, &refracted_ray, depth + 1);
                final_color = final_color * (1.0 - material.transparency)
                    + refracted_color * material.transparency;
            }
        }
        final_color
    }
}

fn reflect(direction: Vec3, normal: Vec3) -> Vec3 {
    direction - normal * 2.0 * direction.dot(normal)
}

fn refract(direction: Vec3, normal: Vec3, eta: f64) -> Option<Vec3> {
    let cos_i = (-direction).dot(normal).max(-1.0).min(1.0);
    let mut n = normal;
    let mut eta_ratio = eta;
    let mut cos_t = cos_i;

    if cos_i < 0.0 {
        cos_t = -cos_i;
    } else {
        n = -normal;
        eta_ratio = 1.0 / eta;
    }

    let k = 1.0 - eta_ratio * eta_ratio * (1.0 - cos_t * cos_t);
    if k < 0.0 {
        None
    } else {
        Some(direction * eta_ratio + n * (eta_ratio * cos_t - k.sqrt()))
    }
}

#[derive(Clone)]
struct FrameConfig {
    width: usize,
    height: usize,
    frame_count: usize,
    max_bounces: u32,
    output_dir: String,
}

struct SceneBuilder;

impl SceneBuilder {
    fn build_textures() -> Vec<Texture> {
        let checker = Texture::Checker {
            name: "Procedural Checker".to_string(),
            color_a: Vec3::new(0.2, 0.6, 0.2),
            color_b: Vec3::new(0.1, 0.3, 0.1),
            scale: 0.5,
        };
        let wood = Texture::Spiral {
            name: "Procedural Wood".to_string(),
            inner: Vec3::new(0.4, 0.2, 0.05),
            outer: Vec3::new(0.7, 0.4, 0.2),
            turns: 2.0,
        };
        let metal = Texture::Gradient {
            name: "Procedural Metal".to_string(),
            top: Vec3::new(0.8, 0.8, 0.85),
            bottom: Vec3::new(0.3, 0.3, 0.35),
        };
        let glass = Texture::Marble {
            name: "Procedural Glass".to_string(),
            tint: Vec3::new(0.6, 0.8, 0.95),
            frequency: 3.0,
        };
        let lava = Texture::Checker {
            name: "Procedural Lava".to_string(),
            color_a: Vec3::new(0.9, 0.3, 0.05),
            color_b: Vec3::new(0.3, 0.0, 0.0),
            scale: 3.0,
        };

        vec![checker, wood, metal, glass, lava]
    }

    fn build_materials() -> Vec<Material> {
        let textures = Self::build_textures();
        vec![
            Material {
                name: "Césped Luminoso".to_string(),
                texture: Texture::from_file_or("assets/grass.ppm", textures[0].clone()),
                albedo: 0.9,
                specular: 0.2,
                shininess: 16.0,
                transparency: 0.0,
                reflectivity: 0.1,
                refractive_index: 1.0,
            },
            Material {
                name: "Madera Tallada".to_string(),
                texture: Texture::from_file_or("assets/wood.ppm", textures[1].clone()),
                albedo: 0.8,
                specular: 0.3,
                shininess: 24.0,
                transparency: 0.0,
                reflectivity: 0.05,
                refractive_index: 1.0,
            },
            Material {
                name: "Metal Pulido".to_string(),
                texture: Texture::from_file_or("assets/metal.ppm", textures[2].clone()),
                albedo: 0.6,
                specular: 0.9,
                shininess: 64.0,
                transparency: 0.0,
                reflectivity: 0.75,
                refractive_index: 1.0,
            },
            Material {
                name: "Cristal Azul".to_string(),
                texture: Texture::from_file_or("assets/glass.ppm", textures[3].clone()),
                albedo: 0.2,
                specular: 0.8,
                shininess: 128.0,
                transparency: 0.85,
                reflectivity: 0.1,
                refractive_index: 1.5,
            },
            Material {
                name: "Lava incandescente".to_string(),
                texture: Texture::from_file_or("assets/lava.ppm", textures[4].clone()),
                albedo: 0.95,
                specular: 0.4,
                shininess: 8.0,
                transparency: 0.0,
                reflectivity: 0.2,
                refractive_index: 1.0,
            },
        ]
    }

    fn build_skybox() -> Skybox {
        let horizon = Texture::Gradient {
            name: "Sky Horizon".to_string(),
            top: Vec3::new(0.45, 0.65, 0.9),
            bottom: Vec3::new(0.9, 0.6, 0.3),
        };
        let zenith = Texture::Gradient {
            name: "Sky Zenith".to_string(),
            top: Vec3::new(0.15, 0.25, 0.6),
            bottom: Vec3::new(0.55, 0.75, 0.95),
        };
        let sunset = Texture::Gradient {
            name: "Sky Sunset".to_string(),
            top: Vec3::new(0.9, 0.5, 0.3),
            bottom: Vec3::new(0.3, 0.1, 0.05),
        };
        Skybox {
            faces: [
                Texture::from_file_or("assets/sky_posx.ppm", horizon.clone()),
                Texture::from_file_or("assets/sky_negx.ppm", horizon.clone()),
                Texture::from_file_or("assets/sky_posy.ppm", zenith.clone()),
                Texture::from_file_or("assets/sky_negy.ppm", sunset.clone()),
                Texture::from_file_or("assets/sky_posz.ppm", horizon.clone()),
                Texture::from_file_or("assets/sky_negz.ppm", sunset.clone()),
            ],
        }
    }

    fn build_frame_scene(time: f64) -> Scene {
        let materials = Self::build_materials();
        let skybox = Self::build_skybox();

        let mut cubes = Vec::new();
        let base_rotation = time * PI * 2.0;

        // Ground platform
        cubes.push(Cube {
            center: Vec3::new(0.0, -2.5, 0.0),
            half_size: Vec3::new(6.0, 0.5, 6.0),
            rotation: Mat3::identity(),
            material_index: 0,
        });

        // Wooden arch rotating slowly
        cubes.push(Cube {
            center: Vec3::new(-2.5, 0.0, -1.5),
            half_size: Vec3::new(0.5, 2.5, 0.5),
            rotation: Mat3::from_euler(base_rotation * 0.25, 0.0, 0.0),
            material_index: 1,
        });
        cubes.push(Cube {
            center: Vec3::new(-2.5, 2.5, -1.5),
            half_size: Vec3::new(2.0, 0.4, 0.5),
            rotation: Mat3::from_euler(base_rotation * 0.25, 0.0, base_rotation * 0.5),
            material_index: 1,
        });

        // Metal tower with rotation
        cubes.push(Cube {
            center: Vec3::new(1.8, 0.0, 1.2),
            half_size: Vec3::new(0.6, 3.0, 0.6),
            rotation: Mat3::from_euler(0.0, base_rotation * 0.75, 0.0),
            material_index: 2,
        });

        // Glass cube floating and rotating
        cubes.push(Cube {
            center: Vec3::new(0.0, 1.5 + (time * 4.0 * PI).sin() * 0.3, 0.0),
            half_size: Vec3::new(1.0, 1.0, 1.0),
            rotation: Mat3::from_euler(base_rotation, base_rotation * 0.5, base_rotation * 0.2),
            material_index: 3,
        });

        // Lava cube for contrast
        cubes.push(Cube {
            center: Vec3::new(
                2.5 * (base_rotation * 0.5).cos(),
                -1.5,
                2.5 * (base_rotation * 0.5).sin(),
            ),
            half_size: Vec3::new(0.7, 0.7, 0.7),
            rotation: Mat3::from_euler(base_rotation * 1.5, 0.0, base_rotation),
            material_index: 4,
        });

        let lights = vec![
            Light {
                position: Vec3::new(4.0, 6.0, -2.0),
                color: Vec3::new(1.0, 0.95, 0.9),
                intensity: 1.4,
            },
            Light {
                position: Vec3::new(-3.0, 5.5, 3.0),
                color: Vec3::new(0.7, 0.8, 1.0),
                intensity: 1.2,
            },
        ];

        Scene {
            materials,
            cubes,
            lights,
            skybox,
            ambient: Vec3::new(0.12, 0.12, 0.12),
        }
    }
}

fn wrap(value: f64) -> f64 {
    value - value.floor()
}

fn parse_arguments() -> FrameConfig {
    let args: Vec<String> = std::env::args().collect();
    let mut width = 640;
    let mut height = 480;
    let mut frame_count = 120;
    let mut max_bounces = 5;
    let mut output_dir = "frames".to_string();

    for arg in args.iter().skip(1) {
        if let Some(value) = arg.strip_prefix("--width=") {
            if let Ok(parsed) = value.parse::<usize>() {
                width = parsed;
            }
        } else if let Some(value) = arg.strip_prefix("--height=") {
            if let Ok(parsed) = value.parse::<usize>() {
                height = parsed;
            }
        } else if let Some(value) = arg.strip_prefix("--frames=") {
            if let Ok(parsed) = value.parse::<usize>() {
                frame_count = parsed.max(1);
            }
        } else if let Some(value) = arg.strip_prefix("--bounces=") {
            if let Ok(parsed) = value.parse::<u32>() {
                max_bounces = parsed.max(1);
            }
        } else if let Some(value) = arg.strip_prefix("--output=") {
            output_dir = value.to_string();
        }
    }

    FrameConfig {
        width,
        height,
        frame_count,
        max_bounces,
        output_dir,
    }
}

fn ensure_output_dir(path: &str) {
    if !Path::new(path).exists() {
        if let Err(err) = fs::create_dir_all(path) {
            panic!(
                "No se pudo crear el directorio de salida '{}': {}",
                path, err
            );
        }
    }
}

fn save_ppm(path: &Path, width: usize, height: usize, pixels: &[Color]) -> Result<(), String> {
    let file = File::create(path).map_err(|err| format!("{}", err))?;
    let mut writer = BufWriter::new(file);
    writeln!(&mut writer, "P3").map_err(|err| format!("{}", err))?;
    writeln!(&mut writer, "{} {}", width, height).map_err(|err| format!("{}", err))?;
    writeln!(&mut writer, "255").map_err(|err| format!("{}", err))?;

    for color in pixels {
        let gamma_corrected = color.clamp(0.0, 1.0).powf(1.0 / 2.2);
        let r = (gamma_corrected.x * MAX_COLOR_VALUE).round() as i32;
        let g = (gamma_corrected.y * MAX_COLOR_VALUE).round() as i32;
        let b = (gamma_corrected.z * MAX_COLOR_VALUE).round() as i32;
        writeln!(&mut writer, "{} {} {}", r, g, b).map_err(|err| format!("{}", err))?;
    }

    writer.flush().map_err(|err| format!("{}", err))?;
    Ok(())
}

fn main() {
    let config = parse_arguments();
    ensure_output_dir(&config.output_dir);

    println!("Resolución: {}x{}", config.width, config.height);
    println!("Fotogramas: {}", config.frame_count);
    println!("Rebotes máximos: {}", config.max_bounces);
    println!("Directorio de salida: {}", config.output_dir);
    println!(
        "Iniciando render del diorama. Este proceso puede tardar varios minutos dependiendo de la resolución."
    );

    let renderer = Renderer {
        width: config.width,
        height: config.height,
        max_bounces: config.max_bounces,
    };

    for frame in 0..config.frame_count {
        let time = frame as f64 / config.frame_count as f64;
        let scene = SceneBuilder::build_frame_scene(time);

        let angle = time * PI * 2.0;
        let orbit_radius = 12.0 + 2.0 * (angle * 0.5).sin();
        let camera_height = 3.5 + (angle * 1.5).sin();
        let camera_position = Vec3::new(
            angle.cos() * orbit_radius,
            camera_height,
            angle.sin() * orbit_radius,
        );
        let target = Vec3::new(0.0, 0.5, 0.0);
        let fov = 45.0 + 12.0 * (angle * 1.7).sin();
        let camera = Camera::new(
            camera_position,
            target,
            Vec3::new(0.0, 1.0, 0.0),
            fov,
            config.width as f64 / config.height as f64,
        );

        println!(
            "Renderizando fotograma {} / {} (fov {:.1}°)",
            frame + 1,
            config.frame_count,
            fov
        );
        let pixels = renderer.render(&scene, &camera);

        let filename = format!("frame_{:04}.ppm", frame);
        let filepath = Path::new(&config.output_dir).join(filename);
        if let Err(err) = save_ppm(&filepath, config.width, config.height, &pixels) {
            eprintln!("No se pudo guardar el fotograma {}: {}", frame, err);
            break;
        }
    }

    println!(
        "Renderizado completado. Usa una herramienta como ffmpeg o ImageMagick para unir los PPM en un video si lo deseas."
    );
}
