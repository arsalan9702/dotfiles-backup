%{

#include <stdio.h>
#include <string.h>

int line_number = 1;
int token_count = 0;

void print_token(const char* token_type, const char* lexeme) {
    token_count++;
    printf("%-4d | %-20s | %-30s | Line: %d\n", 
           token_count, token_type, lexeme, line_number);
}
%}

/* Regular Expression Definitions */
DIGIT       [0-9]
LETTER      [a-zA-Z_]
IDENTIFIER  {LETTER}({LETTER}|{DIGIT})*
INTEGER     {DIGIT}+
FLOAT       {DIGIT}+\.{DIGIT}+([eE][+-]?{DIGIT}+)?
WHITESPACE  [ \t]+
NEWLINE     \n

%%

    /* Keywords (32 tokens) */
"auto"          { print_token("KEYWORD", yytext); }
"break"         { print_token("KEYWORD", yytext); }
"case"          { print_token("KEYWORD", yytext); }
"char"          { print_token("KEYWORD", yytext); }
"const"         { print_token("KEYWORD", yytext); }
"continue"      { print_token("KEYWORD", yytext); }
"default"       { print_token("KEYWORD", yytext); }
"do"            { print_token("KEYWORD", yytext); }
"double"        { print_token("KEYWORD", yytext); }
"else"          { print_token("KEYWORD", yytext); }
"enum"          { print_token("KEYWORD", yytext); }
"extern"        { print_token("KEYWORD", yytext); }
"float"         { print_token("KEYWORD", yytext); }
"for"           { print_token("KEYWORD", yytext); }
"goto"          { print_token("KEYWORD", yytext); }
"if"            { print_token("KEYWORD", yytext); }
"int"           { print_token("KEYWORD", yytext); }
"long"          { print_token("KEYWORD", yytext); }
"register"      { print_token("KEYWORD", yytext); }
"return"        { print_token("KEYWORD", yytext); }
"short"         { print_token("KEYWORD", yytext); }
"signed"        { print_token("KEYWORD", yytext); }
"sizeof"        { print_token("KEYWORD", yytext); }
"static"        { print_token("KEYWORD", yytext); }
"struct"        { print_token("KEYWORD", yytext); }
"switch"        { print_token("KEYWORD", yytext); }
"typedef"       { print_token("KEYWORD", yytext); }
"union"         { print_token("KEYWORD", yytext); }
"unsigned"      { print_token("KEYWORD", yytext); }
"void"          { print_token("KEYWORD", yytext); }
"volatile"      { print_token("KEYWORD", yytext); }
"while"         { print_token("KEYWORD", yytext); }

    /* Arithmetic Operators (5 tokens) */
"+"             { print_token("ARITHMETIC_OP", yytext); }
"-"             { print_token("ARITHMETIC_OP", yytext); }
"*"             { print_token("ARITHMETIC_OP", yytext); }
"/"             { print_token("ARITHMETIC_OP", yytext); }
"%"             { print_token("ARITHMETIC_OP", yytext); }

    /* Relational Operators (6 tokens) */
"=="            { print_token("RELATIONAL_OP", yytext); }
"!="            { print_token("RELATIONAL_OP", yytext); }
"<"             { print_token("RELATIONAL_OP", yytext); }
">"             { print_token("RELATIONAL_OP", yytext); }
"<="            { print_token("RELATIONAL_OP", yytext); }
">="            { print_token("RELATIONAL_OP", yytext); }

    /* Logical Operators (3 tokens) */
"&&"            { print_token("LOGICAL_OP", yytext); }
"||"            { print_token("LOGICAL_OP", yytext); }
"!"             { print_token("LOGICAL_OP", yytext); }

    /* Bitwise Operators (6 tokens) */
"&"             { print_token("BITWISE_OP", yytext); }
"|"             { print_token("BITWISE_OP", yytext); }
"^"             { print_token("BITWISE_OP", yytext); }
"~"             { print_token("BITWISE_OP", yytext); }
"<<"            { print_token("BITWISE_OP", yytext); }
">>"            { print_token("BITWISE_OP", yytext); }

    /* Assignment Operators (11 tokens) */
"="             { print_token("ASSIGN_OP", yytext); }
"+="            { print_token("ASSIGN_OP", yytext); }
"-="            { print_token("ASSIGN_OP", yytext); }
"*="            { print_token("ASSIGN_OP", yytext); }
"/="            { print_token("ASSIGN_OP", yytext); }
"%="            { print_token("ASSIGN_OP", yytext); }
"&="            { print_token("ASSIGN_OP", yytext); }
"|="            { print_token("ASSIGN_OP", yytext); }
"^="            { print_token("ASSIGN_OP", yytext); }
"<<="           { print_token("ASSIGN_OP", yytext); }
">>="           { print_token("ASSIGN_OP", yytext); }

    /* Increment/Decrement Operators (2 tokens) */
"++"            { print_token("INCREMENT_OP", yytext); }
"--"            { print_token("DECREMENT_OP", yytext); }

    /* Delimiters (10 tokens) */
"("             { print_token("DELIMITER", yytext); }
")"             { print_token("DELIMITER", yytext); }
"{"             { print_token("DELIMITER", yytext); }
"}"             { print_token("DELIMITER", yytext); }
"["             { print_token("DELIMITER", yytext); }
"]"             { print_token("DELIMITER", yytext); }
";"             { print_token("DELIMITER", yytext); }
","             { print_token("DELIMITER", yytext); }
"."             { print_token("DELIMITER", yytext); }
":"             { print_token("DELIMITER", yytext); }

    /* Special Operators (3 tokens) */
"?"             { print_token("TERNARY_OP", yytext); }
"->"            { print_token("POINTER_OP", yytext); }
"#"             { print_token("PREPROCESSOR", yytext); }

    /* Constants (2 token types) */
{INTEGER}       { print_token("INT_CONSTANT", yytext); }
{FLOAT}         { print_token("FLOAT_CONSTANT", yytext); }

    /* String Literals */
\"([^\"\n]|\\.)*\"  { print_token("STRING_LITERAL", yytext); }

    /* Character Literals */
'([^'\n]|\\.)' { print_token("CHAR_LITERAL", yytext); }

    /* Identifiers */
{IDENTIFIER}    { print_token("IDENTIFIER", yytext); }

    /* Comments - Single Line */
"//".*          { print_token("COMMENT", yytext); }

    /* Comments - Multi Line */
"/*"([^*]|\*+[^*/])*\*+"/"  { 
    char* temp = yytext;
    while(*temp) {
        if(*temp == '\n') line_number++;
        temp++;
    }
    print_token("COMMENT", "/* ... */"); 
}

    /* Whitespace and Newline */
{WHITESPACE}    { /* Ignore whitespace */ }
{NEWLINE}       { line_number++; }

    /* Unrecognized Character */
.               { 
    printf("ERROR: Unrecognized character '%s' at line %d\n", 
           yytext, line_number); 
}

%%

int yywrap() {
    return 1;
}

int main(int argc, char* argv[]) {
    FILE* input_file;
    
    printf("\n");
    printf("===============================================================\n");
    printf("         LEXICAL ANALYZER FOR C LANGUAGE (FLEX TOOL)          \n");
    printf("===============================================================\n");
    printf("Recognizes 50+ Token Types:\n");
    printf("  - 32 Keywords\n");
    printf("  - Identifiers\n");
    printf("  - Integer and Float Constants\n");
    printf("  - Arithmetic Operators (+, -, *, /, %%)\n");
    printf("  - Relational Operators (==, !=, <, >, <=, >=)\n");
    printf("  - Logical Operators (&&, ||, !)\n");
    printf("  - Bitwise Operators (&, |, ^, ~, <<, >>)\n");
    printf("  - Assignment Operators (=, +=, -=, etc.)\n");
    printf("  - Increment/Decrement Operators (++, --)\n");
    printf("  - Delimiters and Special Operators\n");
    printf("  - String and Character Literals\n");
    printf("  - Comments (Single and Multi-line)\n");
    printf("===============================================================\n\n");
    
    if (argc > 1) {
        input_file = fopen(argv[1], "r");
        if (!input_file) {
            printf("Error: Cannot open file '%s'\n", argv[1]);
            return 1;
        }
        yyin = input_file;
        printf("Analyzing file: %s\n\n", argv[1]);
    } else {
        printf("Enter C code (Press Ctrl+D when done):\n\n");
        yyin = stdin;
    }
    
    printf("%-4s | %-20s | %-30s | %s\n", "No.", "Token Type", "Lexeme", "Line");
    printf("-----+----------------------+--------------------------------+--------\n");
    
    yylex();
    
    printf("-----+----------------------+--------------------------------+--------\n");
    printf("\nTotal Tokens Recognized: %d\n", token_count);
    printf("Total Lines: %d\n\n", line_number);
    
    if (argc > 1) {
        fclose(input_file);
    }
    
    return 0;
}
