/* Sample C Program to Test Lexical Analyzer */
#include <stdio.h>

int main() {
    // Variable declarations
    int a = 10, b = 20;
    float x = 15.5, y = 3.14e2;
    char ch = 'A';
    
    // Arithmetic operations
    int sum = a + b;
    int diff = a - b;
    int prod = a * b;
    int quot = a / b;
    int rem = a % b;
    
    // Relational operations
    if (a > b) {
        printf("a is greater\n");
    } else if (a < b) {
        printf("b is greater\n");
    } else if (a == b) {
        printf("equal\n");
    }
    
    // Logical operations
    if (a > 5 && b < 30) {
        printf("Both conditions true\n");
    }
    
    if (a > 100 || b > 10) {
        printf("At least one true\n");
    }
    
    // Assignment operators
    a += 5;
    b -= 3;
    a *= 2;
    b /= 2;
    
    // Loop constructs
    for (int i = 0; i < 10; i++) {
        sum += i;
    }
    
    while (a > 0) {
        a--;
    }
    
    do {
        b++;
    } while (b < 100);
    
    // Switch case
    switch(ch) {
        case 'A':
            printf("Grade A\n");
            break;
        case 'B':
            printf("Grade B\n");
            break;
        default:
            printf("Other grade\n");
    }
    
    return 0;
}
