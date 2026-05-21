import cv2
import numpy as np

# 1. Inicia a câmera (O número 0 indica a webcam principal do Windows)
cap = cv2.VideoCapture(0)

# Define os limites de cor no padrão HSV (Neste caso, configurado para AZUL)
# Dica: Se quiser rastrear outra cor depois, é só mudar esses números!
limite_inferior = np.array([100, 150, 0])
limite_superior = np.array([140, 255, 255])

print("Câmera iniciada! Pressione a tecla 'q' na janela do vídeo para sair.")

while True:
    # Lê cada frame (foto) do vídeo
    sucesso, frame = cap.read()

    # Se der algum erro na leitura da câmera, encerra o loop
    if not sucesso:
        print("Erro ao acessar a câmera.")
        break

    # 2. Conversão de cores (De RGB para HSV) para lidar melhor com a luz
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 3. Cria a Máscara (Preto e Branco) filtrando apenas a cor desejada
    mascara = cv2.inRange(hsv, limite_inferior, limite_superior)

    # 4. Limpeza de Ruídos (Abertura: apaga pequenos pontos brancos perdidos no fundo)
    kernel = np.ones((5, 5), np.uint8)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel)

    # 5. Encontra os Contornos da silhueta branca na máscara
    contornos, _ = cv2.findContours(
        mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Se o computador encontrou pelo menos um contorno na tela...
    if contornos:
        # Pega apenas o MAIOR contorno (ignora o resto da sujeira)
        maior_contorno = max(contornos, key=cv2.contourArea)

        # 6. Matemática para encontrar o Centro de Massa (Centroide)
        M = cv2.moments(maior_contorno)

        # Evita erro de divisão por zero caso a área seja muito pequena
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            # Desenha uma bolinha vermelha no centro do objeto
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

        # 7. Desenha o Retângulo de rastreamento (a "caixa" verde)
        x, y, w, h = cv2.boundingRect(maior_contorno)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # 8. Exibe as janelas na sua tela
    cv2.imshow("Câmera Original - Rastreador", frame)
    cv2.imshow("Visao do Computador - Mascara", mascara)

    # 9. Condição de parada (Verifica se a tecla 'q' foi apertada)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Desliga a câmera e fecha todas as abas quando o loop terminar
cap.release()
cv2.destroyAllWindows()
