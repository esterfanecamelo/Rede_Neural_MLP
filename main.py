from utils import criar_pastas, preparar_dados
from q1_inicializacao import executar_questao1
from q2_hiperparametros import executar_questao2
from q3_topologias import executar_questao3
from q4_quantidade_dados import executar_questao4
from q5_atributos import executar_questao5
from q6_validacao_inicial import executar_questao6
from q7_validacao_cruzada import executar_questao7


def main():
    criar_pastas()

    dados = preparar_dados()

    print("\n===== EXPERIMENTOS MLP - DRY BEAN DATASET =====")
    print("1 - Questão: Pesos iniciais e funções de ativação")
    print("2 - Questão: Hiperparâmetros")
    print("3 - Questão: Topologias")   
    print("4 - Questão: Quantidade de dados de treinamento")
    print("5 - Questão: Influência dos atributos")
    print("6 - Questão: Validação inicial") 
    print("7 - Questão: Validação cruzada")
    print("0 - Sair")

    opcao = input("\nEscolha uma opção: ")

    if opcao == "1":
        executar_questao1(dados)
    elif opcao == "2":
        executar_questao2(dados)
    elif opcao == "3":
        executar_questao3(dados)
    elif opcao == "4":
        executar_questao4(dados)
    elif opcao == "5":
        executar_questao5(dados)
    elif opcao == "6":
        executar_questao6(dados)
    elif opcao == "7":
        executar_questao7(dados)
    elif opcao == "0":
        print("Encerrando.")
    else:
        print("Opção inválida.")


if __name__ == "__main__":
    main()