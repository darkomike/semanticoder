
class Area {
  
  static square(side) {
    return side * side;
  }

  
  static rectangle(width, height) {
    return width * height;
  }

  
  static triangle(base, height) {
    return 0.5 * base * height;
  }

  
  static trapezoid(a, b, height) {
    return 0.5 * (a + b) * height;
  }

  
  static ellipse(a, b) {
    return Math.PI * a * b;
  }

  
  static circle(radius) {
    return Math.PI * radius * radius;
  }
}

module.exports = Area; 