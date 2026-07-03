/*
  mastertrash_arduino.ino

  Controla o sensor HC-SR04 e o servo MG995.
  Detecta objetos e os comunica ao Raspberry Pi via Serial.
  Recebe comandos e posiciona o servo na calha correta.

  Posições do servo (nenhuma coincide com o neutro, senão o movimento
  fica invisível pra essa classe). SERVO_TRIM desloca todas juntas — use
  isso pra calibrar o "zero" físico em vez de recalcular os 5 ângulos:
    paper   ->   0°
    plastic ->  60°
    (neutro ->  90°, aguardando)
    metal   -> 120°
    organic -> 180°
*/

#include <Servo.h>

// --- Pinos ---
const int TRIG_PIN    = 9;
const int ECHO_PIN    = 10;
const int SERVO_PIN   = 6;

// --- Configurações ---
const int DISTANCE_THRESHOLD_CM = 15;    // Distância mínima para detectar objeto
const int SERVO_NEUTRAL          = 127;  // Posição neutra (aguardando)
const int SERVO_WAIT_MS          = 3000; // Tempo com servo na posição (ms)
const int SERVO_SETTLE_MS        = 500;  // Tempo pro servo terminar de voltar ao neutro

// Pausa fixa antes de rearmar o sensor pro próximo objeto. É de propósito
// simples (só um delay, sem laço/condição) pra NUNCA travar — a versão
// anterior tentava confirmar "área livre" antes de rearmar e podia ficar
// presa demais se o objeto não fosse removido.
const unsigned long REARM_DELAY_MS = 1500;

// Ajuste fino de calibração mecânica: se o "zero" do servo estiver girado
// errado fisicamente, mude só esse número (positivo = horário, negativo =
// anti-horário) em vez de recalcular os 5 ângulos abaixo. Teste e ajuste aos
// poucos (ex: -10, -20...) até o neutro ficar na posição física certa.
const int SERVO_TRIM = -10;

// --- Ângulos por classe ---
const int ANGLE_PAPER   = 37;
const int ANGLE_PLASTIC = 97;
const int ANGLE_METAL   = 157;
const int ANGLE_ORGANIC = 217;

Servo servo;
bool waitingForCommand = false; // Evita enviar OBJECT_DETECTED repetidamente

// ---------------------------------------------------------------------------
int trimmedAngle(int angle) {
  int a = angle + SERVO_TRIM;
  if (a < 0) a = 0;
  if (a > 180) a = 180;
  return a;
}

// ---------------------------------------------------------------------------
void setup() {
  Serial.begin(9600);

  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);

  servo.attach(SERVO_PIN);
  servo.write(trimmedAngle(SERVO_NEUTRAL));

  delay(500);
  Serial.println("MASTERTRASH_READY");
}

// ---------------------------------------------------------------------------
void loop() {
  if (!waitingForCommand) {
    checkSensor();
  }

  if (Serial.available() > 0) {
    String command = Serial.readStringUntil('\n');
    command.trim();
    processCommand(command);
  }
}

// ---------------------------------------------------------------------------
void checkSensor() {
  int distance = measureDistance();
  if (distance > 0 && distance <= DISTANCE_THRESHOLD_CM) {
    Serial.println("OBJECT_DETECTED");
    waitingForCommand = true;
  }
}

// ---------------------------------------------------------------------------
int measureDistance() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  long duration = pulseIn(ECHO_PIN, HIGH, 30000); // Timeout 30ms
  if (duration == 0) return -1;                   // Sem leitura válida

  return (int)(duration * 0.034 / 2);             // Converte para cm
}

// ---------------------------------------------------------------------------
void processCommand(String command) {
  if (command == "MOVE_PAPER") {
    movePaper();
  } else if (command == "MOVE_PLASTIC") {
    movePlastic();
  } else if (command == "MOVE_METAL") {
    moveMetal();
  } else if (command == "MOVE_ORGANIC") {
    moveOrganic();
  } else if (command == "RESET") {
    // A Pi manda isso quando descarta a predição (erro/confiança baixa).
    // O servo nunca saiu do neutro nesse caso, só espera antes de rearmar.
    finishCycle();
  }
  // Comandos desconhecidos são ignorados silenciosamente
}

// ---------------------------------------------------------------------------
void movePaper() {
  servo.write(trimmedAngle(ANGLE_PAPER));
  delay(SERVO_WAIT_MS);
  returnNeutral();
}

void movePlastic() {
  servo.write(trimmedAngle(ANGLE_PLASTIC));
  delay(SERVO_WAIT_MS);
  returnNeutral();
}

void moveMetal() {
  servo.write(trimmedAngle(ANGLE_METAL));
  delay(SERVO_WAIT_MS);
  returnNeutral();
}

void moveOrganic() {
  servo.write(trimmedAngle(ANGLE_ORGANIC));
  delay(SERVO_WAIT_MS);
  returnNeutral();
}

void returnNeutral() {
  servo.write(trimmedAngle(SERVO_NEUTRAL));
  delay(SERVO_SETTLE_MS); // dá tempo do servo terminar de girar de volta
  finishCycle();
}

// ---------------------------------------------------------------------------
// Pausa fixa e depois rearma — sempre termina, nunca trava o sistema.
void finishCycle() {
  delay(REARM_DELAY_MS);
  waitingForCommand = false; // Pronto para detectar novo objeto
}
