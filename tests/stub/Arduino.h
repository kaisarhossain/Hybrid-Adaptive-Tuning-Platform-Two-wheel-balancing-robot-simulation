// Minimal Arduino stand-in: lets g++ syntax-check a generated sketch on a PC.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <algorithm>
#define PI 3.14159265f
#define INPUT_PULLUP 2
#define OUTPUT 1
#define RISING 3
#define F(x) x
#define constrain(a,lo,hi) ((a)<(lo)?(lo):((a)>(hi)?(hi):(a)))
typedef bool boolean;
inline void pinMode(int,int){} inline void analogWrite(int,int){} inline int digitalRead(int){return 0;}
inline int digitalPinToInterrupt(int p){return p;} inline void attachInterrupt(int,void(*)(),int){}
inline void noInterrupts(){} inline void interrupts(){}
inline unsigned long millis(){return 0;} inline unsigned long micros(){return 0;} inline void delay(unsigned long){}
struct SerialT { void begin(long){} int available(){return 0;} int read(){return 0;}
  template<class T> void print(T){} template<class T> void print(T,int){} template<class T> void println(T){} template<class T> void println(T,int){} }; extern SerialT Serial;
struct WireT { void begin(){} void setClock(long){} void beginTransmission(int){} void write(int){} int endTransmission(bool=true){return 0;}
  int requestFrom(int,int,bool=true){return 14;} int read(){return 0;} }; extern WireT Wire;
