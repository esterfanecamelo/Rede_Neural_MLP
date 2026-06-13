from utils import criar_pastas, preparar_dados
from q1_inicializacao import executar_questao1
from q2_hiperparametros import executar_questao2


def main():
    criar_pastas()

    dados = preparar_dados()

    print("\n===== EXPERIMENTOS MLP - DRY BEAN DATASET =====")
    print("1 - Questão: Pesos iniciais e funções de ativação")
    print("2 - Questão: Hiperparâmetros")
    print("0 - Sair")

    opcao = input("\nEscolha uma opção: ")

    if opcao == "1":
        executar_questao1(dados)
    elif opcao == "2":
        executar_questao2(dados)
    elif opcao == "0":
        print("Encerrando.")
    else:
        print("Opção inválida.")


if __name__ == "__main__":
    main()