class Calculator {
    constructor() {
        this.history = [];
    }
    
    add(a, b) {
        const result = a + b;
        this.history.push({operation: 'add', args: [a, b], result});
        return result;
    }
    
    multiply(a, b) {
        const result = a * b;
        this.history.push({operation: 'multiply', args: [a, b], result});
        return result;
    }
    
    getHistory() {
        return this.history.slice();
    }
}