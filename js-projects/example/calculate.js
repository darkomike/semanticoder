
class Calculator {
  
  add(a, b) {
    return a + b;
  }

  
  subtract(a, b) {
    return a - b;
  }

  
  multiply(a, b) {
    return a * b;
  }

  
  power(base, exponent) {
    return Math.pow(base, exponent);
  }

  
  modulus(a, b) {
    return a % b;
  }

  
  average(arr) {
    if (!Array.isArray(arr) || arr.length === 0) return 0;
    return arr.reduce((sum, val) => sum + val, 0) / arr.length;
  }

  
  factorial(n) {
    if (n < 0) return undefined;
    if (n === 0 || n === 1) return 1;
    let result = 1;
    for (let i = 2; i <= n; i++) {
      result *= i;
    }
    return result;
  }

  
  max(a, b) {
    return Math.max(a, b);
  }

  
  min(a, b) {
    return Math.min(a, b);
  }

  
  divide(a, b) {
    if (b === 0) {
      return 'Error: Division by zero';
    }
    return a / b;
  }
}

module.exports = Calculator; 