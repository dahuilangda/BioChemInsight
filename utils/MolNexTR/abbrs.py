""" Set of common abbreviations in molecular images"""
from typing import List
import re


ORGANIC_SET = {'B', 'C', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I'}

RGROUP_SYMBOLS = ['R', 'R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8', 'R9', 'R10', 'R11', 'R12',
                  'Ra', 'Rb', 'Rc', 'Rd', 'Rf',
                  'Ra1', 'Ra2', 'Ra3', 'Ra4', 'Ra5', 'Ra6', 'Ra7', 'Ra8', 'Ra9',
                  'Rb1', 'Rb2', 'Rb3', 'Rb4', 'Rb5', 'Rb6', 'Rb7', 'Rb8', 'Rb9',
                  'Rc1', 'Rc2', 'Rc3', 'Rc4', 'Rc5', 'Rc6', 'Rc7', 'Rc8', 'Rc9',
                  'Rd1', 'Rd2', 'Rd3', 'Rd4', 'Rd5', 'Rd6', 'Rd7', 'Rd8', 'Rd9',
                  'Rf1', 'Rf2', 'Rf3', 'Rf4', 'Rf5', 'Rf6', 'Rf7', 'Rf8', 'Rf9',
                  'Ry', 'Rz',
                  'X', 'Y', 'Z', 'Q', 'A', 'E', 'Ar', 'Ar1', 'Ar2', 'Ari', 'Ar3', 'Ar4','Ar5','Ar6','Ar7',"R'",
                  '1*', '2*','3*', '4*','5*', '6*','7*', '8*','9*', '10*','11*', '12*','[a*]', '[b*]','[c*]', '[d*]',"EWG",'Nu']

PLACEHOLDER_ATOMS = ["Lv", "Lu", "Nd", "Yb", "At", "Fm", "Er"]

class Substitution(object):
    '''Define common substitutions for chemical shorthand'''
    def __init__(self, abbrvs, smarts, smiles, probability):
        assert type(abbrvs) is list
        self.abbrvs = abbrvs
        self.smarts = smarts
        self.smiles = smiles
        self.probability = probability

SUBSTITUTIONS: List[Substitution] = [
    Substitution(['NO2', 'O2N'], '[N+](=O)[O-]', "[N+](=O)[O-]", 0.5),
    Substitution(['N2'], '[N+]=[N-]', "[N+]=[N-]", 0),
    Substitution(['CHO', 'OHC'], '[CH1](=O)', "[CH1](=O)", 0.5),
    Substitution(['CO2Et', 'COOEt','EtO2C'], 'C(=O)[OH0;D2][CH2;D2][CH3]', "[C](=O)OCC", 0.5),

    Substitution(['OAc'], '[OH0;X2]C(=O)[CH3]', "[O]C(=O)C", 0.7),
    Substitution(['NHAc'], '[NH1;D2]C(=O)[CH3]', "[NH]C(=O)C", 0.7),
    Substitution(['Ac'], 'C(=O)[CH3]', "[C](=O)C", 0.1),

    Substitution(['OBz'], '[OH0;D2]C(=O)[cH0]1[cH][cH][cH][cH][cH]1', "[O]C(=O)c1ccccc1", 0.7),  # Benzoyl
    Substitution(['Bz'], 'C(=O)[cH0]1[cH][cH][cH][cH][cH]1', "[C](=O)c1ccccc1", 0.2),  # Benzoyl

    Substitution(['OBn'], '[OH0;D2][CH2;D2][cH0]1[cH][cH][cH][cH][cH]1', "[O]Cc1ccccc1", 0.7),  # Benzyl
    Substitution(['Bn'], '[CH2;D2][cH0]1[cH][cH][cH][cH][cH]1', "[CH2]c1ccccc1", 0.2),  # Benzyl

    Substitution(['NHBoc'], '[NH1;D2]C(=O)OC([CH3])([CH3])[CH3]', "[NH1]C(=O)OC(C)(C)C", 0.6),
    Substitution(['NBoc'], '[NH0;D3]C(=O)OC([CH3])([CH3])[CH3]', "[NH1]C(=O)OC(C)(C)C", 0.6),
    Substitution(['Boc'], 'C(=O)OC([CH3])([CH3])[CH3]', "[C](=O)OC(C)(C)C", 0.2),

    


    Substitution(['Cbm'], 'C(=O)[NH2;D1]', "[C](=O)N", 0.2),
    Substitution(['Cbz'], 'C(=O)OC[cH]1[cH][cH][cH1][cH][cH]1', "[C](=O)OCc1ccccc1", 0.4),
    Substitution(['Cy'], '[CH1;X3]1[CH2][CH2][CH2][CH2][CH2]1', "[CH1]1CCCCC1", 0.3),
    Substitution(['OCy'], '[O]C1CCCCC1', "[O]C1CCCCC1", 0.5),  # Phenyl
    Substitution(['Fmoc'], 'C(=O)O[CH2][CH1]1c([cH1][cH1][cH1][cH1]2)c2c3c1[cH1][cH1][cH1][cH1]3',
                 "[C](=O)OCC1c(cccc2)c2c3c1cccc3", 0.6),
    Substitution(['Mes'], '[cH0]1c([CH3])cc([CH3])cc([CH3])1', "[c]1c(C)cc(C)cc(C)1", 0.5),
    Substitution(['OMs'], '[OH0;D2]S(=O)(=O)[CH3]', "[O]S(=O)(=O)C", 0.7),
    Substitution(['Ms'], 'S(=O)(=O)[CH3]', "[S](=O)(=O)C", 0.2),
    Substitution(['Ph'], '[cH0]1[cH][cH][cH1][cH][cH]1', "[c]1ccccc1", 0.5),
    Substitution(['PMB'], '[CH2;D2][cH0]1[cH1][cH1][cH0](O[CH3])[cH1][cH1]1', "[CH2]c1ccc(OC)cc1", 0.2),
    Substitution(['Py'], '[cH0]1[n;+0][cH1][cH1][cH1][cH1]1', "[c]1ncccc1", 0.1),
    Substitution(['SEM'], '[CH2;D2][CH2][Si]([CH3])([CH3])[CH3]', '[CH2]OCC[Si](C)(C)C', 0.2),
    Substitution(['Suc'], 'C(=O)[CH2][CH2]C(=O)[OH]', "[C](=O)CCC(=O)O", 0.2),
    Substitution(['TBS'], '[Si]([CH3])([CH3])C([CH3])([CH3])[CH3]', "[Si](C)(C)C(C)(C)C", 0.5),
    Substitution(['OTBS'], 'O[Si](C)(C)C(C)(C)CC', '[O][Si](C)(C)C(C)(C)C', 0.5),
    Substitution(['TBZ'], 'C(=S)[cH]1[cH][cH][cH1][cH][cH]1', "[C](=S)c1ccccc1", 0.2),
    Substitution(['OTf'], '[OH0;D2]S(=O)(=O)C(F)(F)F', "[O]S(=O)(=O)C(F)(F)F", 0.7),
    Substitution(['Tf'], 'S(=O)(=O)C(F)(F)F', "[S](=O)(=O)C(F)(F)F", 0.2),
    Substitution(['TFA'], 'C(=O)C(F)(F)F', "[C](=O)C(F)(F)F", 0.3),
    Substitution(['TMS',"SiR2","SiR23"], '[Si]([CH3])([CH3])[CH3]', "[Si](C)(C)C", 0.5),
    Substitution(['Ts'], 'S(=O)(=O)c1[cH1][cH1][cH0]([CH3])[cH1][cH1]1', "[S](=O)(=O)c1ccc(C)cc1", 0.6),  # Tos
    Substitution(['OTMS', 'OSiR2', 'OSiR23'], 'O[Si](C)(C)C', '[O][Si](C)(C)C', 0.5),
    Substitution(['OPO(OEt)2'], '[O]P(=O)(OCC)OCC', "[O]P(=O)(OCC)OCC", 0.2),  # Tos
    Substitution(['OPO(OMe)2'], '[O]P(=O)(OC)OC', "[O]P(=O)(OC)OC", 0.2),
    Substitution(['TBDPSO','OTBDPS'], '[O][Si](C(C)(C)C)(c1ccccc1)c1ccccc1', '[O][Si](C(C)(C)C)(c1ccccc1)c1ccccc1', 0.2),  # Tos
    Substitution(['SO2Ph'], '[S](=O)(=O)c1ccccc1', '[S](=O)(=O)c1ccccc1', 0.5),
    Substitution(['SO2Me'], '[S](=O)(=O)[CH3]', '[S](=O)(=O)C', 0.5),
    Substitution(['SO2Et'], '[S](=O)(=O)[CH2;D2][CH3]', '[S](=O)(=O)CC', 0.5),
    Substitution(['SO2iPr'], '[S](=O)(=O)[CH1;D3]([CH3])[CH3]', '[S](=O)(=O)C(C)C', 0.5),
    Substitution(['SO2tBu'], '[S](=O)(=O)[CH0]([CH3])([CH3])[CH3]', '[S](=O)(=O)C(C)(C)C', 0.5),
    Substitution(['Piv'], '[C](=O)C(C)(C)C', '[C](=O)C(C)(C)C', 0.5),
    Substitution(['PivO','OPiv'], '[O]C(=O)C(C)(C)C', "[O]C(=O)C(C)(C)C", 0.5),  # Phenyl



    # Alkyl chains

    Substitution(['OMe', 'MeO'], '[OH0;D2][CH3;D1]', "[O]C", 0.3),
    Substitution(['OAr'], '[O](*)', '[O](*)', 0.5),
    Substitution(['SMe', 'MeS'], '[SH0;D2][CH3;D1]', "[S]C", 0.3),
    Substitution(['NMe', 'MeN'], '[N;X3][CH3;D1]', "[NH]C", 0.3),
    Substitution(['Me'], '[CH3;D1]', "[CH3]", 0.1),
    Substitution(['OEt', 'EtO'], '[OH0;D2][CH2;D2][CH3]', "[O]CC", 0.5),
    Substitution(['Et', 'C2H5'], '[CH2;D2][CH3]', "[CH2]C", 0.3),
    Substitution(['Pr', 'nPr', 'n-Pr'], '[CH2;D2][CH2;D2][CH3]', "[CH2]CC", 0.3),
    Substitution(['Bu', 'nBu', 'n-Bu'], '[CH2;D2][CH2;D2][CH2;D2][CH3]', "[CH2]CCC", 0.3),
    Substitution(['OPh', 'OPh'], '[O]c1ccccc1', "[O]c1ccccc1", 0.2),

    # Branched
    Substitution(['iPr', 'i-Pr'], '[CH1;D3]([CH3])[CH3]', "[CH1](C)C", 0.2),
    Substitution(['iPrO', 'i-PrO','OiPr'], '[OH0;D2][CH1;D3]([CH3])[CH3]', "[O]C(C)C", 0.2),
    Substitution(['iBu', 'i-Bu'], '[CH2;D2][CH1;D3]([CH3])[CH3]', "[CH2]C(C)C", 0.2),
    Substitution(['OiBu'], '[OH0;D2][CH2;D2][CH1;D3]([CH3])[CH3]', "[O]CC(C)C", 0.2),
    Substitution(['OtBu'], '[OH0;D2][CH0]([CH3])([CH3])[CH3]', "[O]C(C)(C)C", 0.6),
    Substitution(['tBu', 't-Bu'], '[CH0]([CH3])([CH3])[CH3]', "[C](C)(C)C", 0.3),
    Substitution(['CO2Me', 'MeO2C'], '[C](=O)OC', "[C](=O)OC", 0.3),
    Substitution(['MeO2CO', 'OCO2Me'], '[O]C(=O)OC', "[O]C(=O)OC", 0.3),
    Substitution(['ONa', 'NaO'], '[O-].[Na+]', "[O-].[Na+]", 0.3),

    # Other shorthands (MIGHT NOT WANT ALL OF THESE)
    Substitution(['CF3', 'F3C'], '[CH0;D4](F)(F)F', "[C](F)(F)F", 0.5),
    Substitution(['NCF3', 'F3CN'], '[N;X3][CH0;D4](F)(F)F', "[NH]C(F)(F)F", 0.5),
    Substitution(['OCF3', 'F3CO'], '[OH0;X2][CH0;D4](F)(F)F', "[O]C(F)(F)F", 0.5),
    Substitution(['CCl3'], '[CH0;D4](Cl)(Cl)Cl', "[C](Cl)(Cl)Cl", 0.5),
    Substitution(['CO2H', 'HO2C', 'COOH'], 'C(=O)[OH]', "[C](=O)O", 0.5),  # COOH
    Substitution(['CN', 'NC'], 'C#[ND1]', "[C]#N", 0.5),
    Substitution(['OCH3', 'H3CO','CH3O'], '[OH0;D2][CH3]', "[O]C", 0.4),
    Substitution(['SO3H', 'HO3S'], 'S(=O)(=O)[OH]', "[S](=O)(=O)O", 0.4),


    ###MOLNEXTR
    Substitution(['C5H17', 'C5H11', 'C5H14'], 'CCCCC', '[CH2]CCCC', 0.0),
    Substitution(['C4H9', 'C4H10'], 'CCCC', '[CH2]CCC', 0.0),
    Substitution(['C3H7', 'C3H8'], 'CCC', '[CH2]CC', 0.0),
    Substitution(['C2H5', 'C2H6'], 'CC', '[CH2]C', 0.0),
    Substitution(['C11H23', 'C17H23'], 'CCCCCCCCCCC', '[CH2]CCCCCCCCCC', 0.0),
    Substitution(['Alyl', 'Allyl'], 'C=CC', '[CH2]C=C', 0.0),
    Substitution(['OAll', 'OAlI'], 'OCC=C', '[O]CC=C', 0.0),

    Substitution(['N3'], 'N=[N+]=[N-]', '[N]=[N+]=[N-]', 0.2),
    Substitution(['N2+'], 'N#[N+]', "N#[N+]", 0),
    Substitution(['N2'], '[N+]=[N-]', "[N+]=[N-]", 0),
    Substitution(['Tos','Tcs'], 'S(=O)(=O)c1[cH1][cH1][cH0]([CH3])[cH1][cH1]1', "[S](=O)(=O)c1ccc(C)cc1", 0),  # Tos
    Substitution(['OTBDMS'], '[OH0;D2][Si](C)(C)C(C)(C)C', "[O][Si](C)(C)C(C)(C)C", 0),  # TBDMS
    Substitution(['CH3O'], '[OH0;D2][CH3]', "[O]C", 0),
    Substitution(['OCN'], 'N=C=O', '[N]=C=O', 0),
    Substitution(['SO2NH2'], 'S(N)(=O)=O', '[S](N)(=O)=O', 0),
    Substitution(['NHCOtBu'], 'NC(=O)C(C)(C)C', '[NH]C(=O)C(C)(C)C', 0),
    Substitution(['SPh'], 'Sc1ccccc1', '[S]c1ccccc1', 0),
    Substitution(['EtOH'], '[CH2;D2][CH3;D1][OH0;D2]', '[O]CC', 0),  # Ethanol
    Substitution(['TBA'], '[CH3;D1][C;D4]([CH3;D1])([CH3;D1])[CH3;D1]', "[CH3]C(C)(C)C", 0),  # Tert-Butyl alcohol
    Substitution(['DMF'], 'CN(C)C=O', "CN(C)C=O", 0),  # Dimethylformamide
    Substitution(['DMSO'], 'CS(=O)C', "CS(=O)C", 0),  # Dimethyl sulfoxide
    Substitution(['THF'], '[CH;D3]1[CH2][CH2][CH2][OH0;D2]1', "[CH]1CCCO1", 0),  # Tetrahydrofuran-2-yl
#Substitution(['C19H15'], 'CC1=CC=CC=C1C2=CC=CC=C2C3=CC=CC=C3', 'CC1=CC=CC=C1C2=CC=CC=C2C3=CC=CC=C3', 0.5),# Trityl
    ### complex substituents
    Substitution(['-ClO4'], "Cl([O-])(=O)(=O)=O", "Cl([O-])(=O)(=O)=O", 0),  
    Substitution(['-OTf'], "O=S(=O)([O-])C(F)(F)F", "O=S(=O)([O-])C(F)(F)F", 0),  
    Substitution(['-BF4','BF4'], 'F[B-](F)(F)F', "F[B-](F)(F)F", 0),  



    Substitution(['Ac'], 'CC(=O)', '[C](=O)C', 0.2),
    Substitution(['Me3SiO'], '[O][Si](C)(C)C', "[O][Si](C)(C)C", 0.2),
    Substitution(['CO2CH2Bn'], '[C](=O)O[CH2]c1ccccc1', "[C](=O)O[CH2]c1ccccc1", 0.2),
    Substitution(['NMe'], '[N]C', '[NH]C', 0.2),
    Substitution(['TIPS'], '[Si](C(C)C)(C(C)C)C(C)C', '[Si](C(C)C)(C(C)C)C(C)C', 0.2),
    Substitution(['TlPS'], 'C', '[Si](C(C)C)(C(C)C)C(C)C', 0.2),
    Substitution(['C6F5'], ' c1c(F)c(F)c(F)c(F)c1(F)', ' [c]1c(F)c(F)c(F)c(F)c1(F)', 0.2),
    Substitution(['OC6Cl5'], '[O]c1c(Cl)c(Cl)c(Cl)c(Cl)c1(Cl)', '[O]c1c(Cl)c(Cl)c(Cl)c(Cl)c1(Cl)', 0.2),
    Substitution(['nC5H11', 'C5H11'], 'CCCCC', '[CH2]CCCC', 0.2),
    Substitution(['nC4H9', 'C4H9'], 'CCCC', '[CH2]CCC', 0.2),
    Substitution(['pTol','Tol'], '[c]1ccc(C)cc1', '[c]1ccc(C)cc1', 0.2),
    Substitution(['PMP'], '[C]2=CC=C(OC)C=C2', '[C]2=CC=C(OC)C=C2', 0.2),
    Substitution(['OPMP'], '[O]C2=CC=C(OC)C=C2', '[O]C2=CC=C(OC)C=C2', 0.2),
    Substitution(['NMe2','Me2N'], '[N](C)C', '[N](C)C', 0.2),
    Substitution(['C(O)NMe2'], '[C](=O)N(C)C', '[C](=O)N(C)C', 0.2),
    Substitution(['C(O)Et'], '[C](=O)CC', '[C](=O)CC', 0.2),
    Substitution(['CHPh2',"CH(Ph)2"], '[CH](c1ccccc1)c1ccccc1', '[CH](c1ccccc1)c1ccccc1', 0.2),



    Substitution(['4-BrC6H4', 'BrC6H4'], 'c1ccc(Br)cc1', '[c]1ccc(Br)cc1', 0.4),
    Substitution(['2-BrC6H4'], 'c1c(Br)cccc1', '[c]1c(Br)cccc1', 0.4),
    Substitution(['3-BrC6H4'], 'c1cc(Br)ccc1', '[c]1cc(Br)ccc1', 0.4),
    Substitution(['CF3C6H3', '3,5-CF3C6H3', '(CF3)C6H3'], '[C](F)(F)F', '[c]1cc(C(F)(F)F)cc(C(F)(F)F)c1', 0.4),
    Substitution(['4-CO2MeC6H4'], 'C(=O)Oc1ccc(C)cc1', "[c]1ccc(C(=O)OC)cc1", 0.5),
    Substitution(['3-CO2MeC6H4'], 'C(=O)Oc1cc(C)ccc1', "[c]1cc(C(=O)OC)ccc1", 0.5),
    Substitution(['1-Napth', 'Napdh', '17Napdh'], 'c1ccc2ccccc2c1', '[c]1cccc2ccccc12', 0.5),
    Substitution(['2-MeC6H4'], 'c1c(C)cccc1', '[c]1c(C)cccc1', 0.5),
    Substitution(['3-MeC6H4'], 'c1cc(C)ccc1', '[c]1cc(C)ccc1', 0.5),
    Substitution(['4-MeC6H4', 'MeC6H4', 'AeC6H4', '4MeC6H4'], 'c1ccc(C)cc1', '[c]1ccc(C)cc1', 0.5),
    Substitution(['4-OMeC6H4', 'OMeC6H4'], 'c1ccc(OC)cc1', '[c]1ccc(OC)cc1', 0.5),
    Substitution(['3-OMeC6H4', '3OMeC6H4'], 'c1cc(OC)ccc1', '[c]1cc(OC)ccc1', 0.5),
    Substitution(['4-MeOC6H4', 'MeOC6H4', 'p-MeO-C6H4', '4-MeO'], 'c1ccc(CO)cc1', '[c]1ccc(OC)cc1', 0.5),
    Substitution(['2-MeOC6H4', 'C6H4OMe-2'], 'c1c(CO)cccc1', '[c]1c(OC)cccc1', 0.5),
    Substitution(['2-ClC6H4'], 'c1c(Cl)cccc1', '[c]1c(Cl)cccc1', 0.2),
    Substitution(['4-ClC6H4', 'C6H4Cl-4', 'ClC6H4'], 'c1ccc(Cl)cc1', '[c]1ccc(Cl)cc1', 0.5),
    Substitution(['4-FC6H4'], 'c1ccc(F)cc1', '[c]1ccc(F)cc1', 0.5),  
    Substitution(['4-CF3C6H4', 'A4CF3C6H4', '4CF3C6H4'], 'c1ccc(cc1)C(F)(F)F', '[c]1ccc(C(F)(F)F)cc1', 0.5),
    Substitution(['4-NO2C6H4','NO2C6H4','PNP','4NO2C6H4'], '[c]1ccc(cc1)[N+](=O)[O-]', "[c]1ccc(cc1)[N+](=O)[O-]", 0.5),
    Substitution(['2-thienyl'], '[c]1[s]ccc1', "[c]1[s]ccc1", 0.5),
    Substitution(['2-furyl','Z'], '[c]1occc1', "[c]1occc1", 0.5),
    Substitution(['2-pyridyl'], 'c1ncccc1', '[c]1ncccc1', 0.5),
    Substitution(['3-pyridyl'], 'c1ccncc1', '[c]1cccnc1', 0.5),
    Substitution(['2,4-Cl2C6H3', '2, 4-Cl2C6H3', 'Cl2C6H3'], 'c1c(Cl)cc(Cl)cc1', '[c]1c(Cl)cc(Cl)cc1', 0.5),

    Substitution(['[CF3]2C6H3', '3,5-[CF3]2C6H3','3,5-(CF3)2C6H3'], '[c]1cc(C(F)(F)F)cc(C(F)(F)F)c1', "[c]1cc(C(F)(F)F)cc(C(F)(F)F)c1", 0.4),

   ###NEW
    Substitution(['B(OH)2', 'B(0H)2'], 'B(O)O', '[B](O)O', 0.5),
    Substitution(['CF2H', 'HF2C', 'F2C'], 'C(F)(F)', '[CH](F)F', 0.5),
    Substitution(['SCF3', 'ScF3'], 'SC(F)(F)F', '[S]C(F)(F)F', 0.5),
    Substitution(['SO3F'], 'S(=O)(=O)F', '[S](=O)(=O)F', 0.5),
    Substitution(['F3'],'(F)(F)F','(F)(F)F',0.5),
    Substitution(['Me3Si'],'[Si](C)(C)C','[Si](C)(C)C',0.5),
    Substitution(['(H)'], 'H', '[H]', 0.5),
    Substitution(['CN'], 'C#N', '[C]#N', 0.5),

    Substitution(['N((SO2Ph))2'],'N(S(=O)(=O)c1ccccc1)S(=O)(=O)c1ccccc1','N(S(=O)(=O)c1ccccc1)S(=O)(=O)c1ccccc1',0.5),
    Substitution(['NHTs'], 'NS(=O)(=O)c1ccc(cc1)C', '[NH]S(=O)(=O)c1ccc(C)cc1', 0.5),
    Substitution(['OCOCH3'], 'OC(=O)C', '[O]C(=O)C', 0.5),
    Substitution(['CO2tBu', 'CO2tBu'], 'C(=O)OC(C)(C)C', '[C](=O)OC(C)(C)C', 0.3),#这个替换好像不太对
    Substitution(['ScH3', 'SCH3'], 'SC', '[S]C', 0.5),
    Substitution(['n-Pent'], 'CCCCC', '[CH2]CCCC', 0.5),
    Substitution(['SP'], 'S[P]', "SP", 0),
    Substitution(['SN'], 'SN', 'SN', 0),
    Substitution(['AgSe', 'AgScF3'], '[Ag+].[S-]C(F)(F)F', '[Ag+].[S-]C(F)(F)F', 0),

    Substitution(['NCO'], 'N=C=O', '[N]=C=O', 0.4),
    Substitution(['NCS'], 'N=C=S', '[N]=C=S', 0.4),
    Substitution(['SCN'], 'SC#N', '[S]C#N', 0.4),
    Substitution(['CH3S'], 'SC', '[S]C', 0.5),
    Substitution(['COCH3', 'CH3CO'], 'C(=O)C', '[C](=O)C', 0.4),
    Substitution(['CF2CF3'], 'C(F)(F)C(F)(F)F', '[C](F)(F)C(F)(F)F', 0.5),
    Substitution(['SF5'], 'S(F)(F)(F)(F)F', '[S](F)(F)(F)(F)F', 0.4),
    Substitution(['SF3'], 'S(F)(F)F', '[S](F)(F)F', 0.4),
    Substitution(['BOC'], 'C(=O)OC(C)(C)C', '[C](=O)OC(C)(C)C', 0.2),
    Substitution(['BOCNH', 'NHBOC'], 'NC(=O)OC(C)(C)C', '[NH]C(=O)OC(C)(C)C', 0.6),
    Substitution(['CONH', 'CONH2', 'C(O)NH2', 'C(O)N'], 'C(=O)N', '[C](=O)N', 0.3),
    Substitution(['NHCOCH3', 'CH3CONH', 'AcNH', 'AcHN'], 'NC(=O)C', '[NH]C(=O)C', 0.6),
    Substitution(['CH2OCH3'], 'COC', '[CH2]OC', 0.5),
    Substitution(['CO2Na', 'NaO2C', 'COONa', 'NaOCO'], 'C(=O)[O-].[Na+]', '[C](=O)[O-].[Na+]', 0.4),
    Substitution(['CO2K', 'KO2C'], 'C(=O)[O-].[K+]', '[C](=O)[O-].[K+]', 0.4),
    Substitution(['SO3Na', 'NaO3S'], 'S(=O)(=O)[O-].[Na+]', '[S](=O)(=O)[O-].[Na+]', 0.4),
    Substitution(['SO3K'], 'S(=O)(=O)[O-].[K+]', '[S](=O)(=O)[O-].[K+]', 0.4),
    Substitution(['OSO3H'], 'OS(=O)(=O)O', '[O]S(=O)(=O)O', 0.5),
    Substitution(['SO2H'], 'S(=O)O', '[S](=O)O', 0.4),
]

SUBSTITUTIONS += [
    Substitution([f'C{n}H{2 * n + 1}'], 'C' * n, '[CH2]' + 'C' * (n - 1), 0)
    for n in range(2, 25)
]

DERIVED_SUBSTITUTIONS: List[Substitution] = [
    Substitution(['SO3-'], '[#16&D4&H0](=[#8&D1&H0])(=[#8&D1&H0])-[#8&D1&H0&-]', 'O=[S](=O)[O-]', 0.4),
    Substitution(['SO3'], '[#16&D4&H0](=[#8&D1&H0])(=[#8&D1&H0])-[#8&D1&H0&-]', 'O=[S](=O)[O-]', 0.4),
    Substitution(['NaO3SO'], '[#8&D1&H0]=[#16&D4&H0](=[#8&D1&H0])(-[#8&D1&H0&-])-[#8&D2&H0].[#11&D0&H0&+]', 'O=S(=O)([O-])[O].[Na+]', 0.4),
    Substitution(['COO-'], '[#6&D3&H0](=[#8&D1&H0])-[#8&D1&H0&-]', 'O=[C][O-]', 0.4),
    Substitution(['CH3CH2'], '[#6&D1&H3]-[#6&D2&H2]', 'C[CH2]', 0.4),
    Substitution(['C6H5'], '[#6&D3&H0]1:[#6&D2&H1]:[#6&D2&H1]:[#6&D2&H1]:[#6&D2&H1]:[#6&D2&H1]:1', 'c1cc[c]cc1', 0.4),
    Substitution(['OMOM'], '[#8&D2&H0]-[#6&D2&H2]-[#8&D2&H0]-[#6&D1&H3]', 'COC[O]', 0.4),
    Substitution(['HOCH2'], '[#8&D1&H1]-[#6&D2&H2]', 'O[CH2]', 0.4),
    Substitution(['H3CO2C'], '[#6&D3&H0](=[#8&D1&H0])-[#8&D2&H0]-[#6&D1&H3]', 'CO[C]=O', 0.4),
    Substitution(['OTHP'], '[#8&D2&H0]-[#6&D3&H1]1-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#8&D2&H0]-1', 'C1CCC([O])OC1', 0.4),
    Substitution(['MOMO'], '[#6&D1&H3]-[#8&D2&H0]-[#6&D2&H2]-[#8&D2&H0]', 'COC[O]', 0.4),
    Substitution(['H5C2'], '[#6&D1&H3]-[#6&D2&H2]', 'C[CH2]', 0.4),
    Substitution(['CONHOH'], '[#6&D3&H0](=[#8&D1&H0])-[#7&D2&H1]-[#8&D1&H1]', 'O=[C]NO', 0.4),
    Substitution(['TBDMSO'], '[#14&D4&H0](-[#6&D4&H0](-[#6&D1&H3])(-[#6&D1&H3])-[#6&D1&H3])(-[#6&D1&H3])(-[#6&D1&H3])-[#8&D2&H0]', 'CC(C)(C)[Si](C)(C)[O]', 0.4),
    Substitution(['CO2-'], '[#6&D3&H0](=[#8&D1&H0])-[#8&D1&H0&-]', 'O=[C][O-]', 0.4),
    Substitution(['COO'], '[#6&D3&H0](=[#8&D1&H0])-[#8&D1&H0&-]', 'O=[C][O-]', 0.4),
    Substitution(['PO3H2'], '[#15&D4&H0](=[#8&D1&H0])(-[#8&D1&H1])-[#8&D1&H1]', 'O=[P](O)O', 0.4),
    Substitution(['CO2'], '[#6&D3&H0](=[#8&D1&H0])-[#8&D1&H0&-]', 'O=[C][O-]', 0.4),
    Substitution(['THPO'], '[#6&D2&H2]1-[#6&D3&H1](-[#8&D2&H0]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-1)-[#8&D2&H0]', 'C1CCC([O])OC1', 0.4),
    Substitution(['O3S'], '[#8&D1&H0]=[#16&D4&H0](=[#8&D1&H0])-[#8&D1&H0&-]', 'O=[S](=O)[O-]', 0.4),
    Substitution(['OCOEt'], '[#8&D2&H0]-[#6&D3&H0](=[#8&D1&H0])-[#6&D2&H2]-[#6&D1&H3]', 'CCC(=O)[O]', 0.4),
    Substitution(['CF2'], '[#6&D3&H1](-[#9&D1&H0])-[#9&D1&H0]', 'F[CH]F', 0.4),
    Substitution(['BocNH'], '[#8&D2&H0](-[#6&D4&H0](-[#6&D1&H3])(-[#6&D1&H3])-[#6&D1&H3])-[#6&D3&H0](=[#8&D1&H0])-[#7&D2&H1]', 'CC(C)(C)OC(=O)[NH]', 0.4),
    Substitution(['MeO2S'], '[#6&D1&H3]-[#16&D4&H0](=[#8&D1&H0])=[#8&D1&H0]', 'C[S](=O)=O', 0.4),
    Substitution(['OLi'], '[#8&D2&H0]-[#3&D1&H0]', '[Li][O]', 0.4),
    Substitution(['n-C4H9'], '[#6&D1&H3]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]', 'CCC[CH2]', 0.4),
    Substitution(['OCF2CF2H'], '[#8&D2&H0]-[#6&D4&H0](-[#9&D1&H0])(-[#9&D1&H0])-[#6&D3&H1](-[#9&D1&H0])-[#9&D1&H0]', 'FC(F)C(F)(F)[O]', 0.4),
    Substitution(['HONH'], '[#8&D1&H1]-[#7&D2&H1]', 'O[NH]', 0.4),
    Substitution(['H2O3P'], '[#15&D4&H0](=[#8&D1&H0])(-[#8&D1&H1])-[#8&D1&H1]', 'O=[P](O)O', 0.4),
    Substitution(['H7C3'], '[#6&D1&H3]-[#6&D2&H2]-[#6&D2&H2]', 'CC[CH2]', 0.4),
    Substitution(['H9C4'], '[#6&D1&H3]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]', 'CCC[CH2]', 0.4),
    Substitution(['SnBu3'], '[#50&D4&H0](-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D1&H3])(-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D1&H3])-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D1&H3]', 'CCC[CH2][Sn]([CH2]CCC)[CH2]CCC', 0.4),
    Substitution(['CH3CH2O'], '[#6&D1&H3]-[#6&D2&H2]-[#8&D2&H0]', 'CC[O]', 0.4),
    Substitution(['O2NCH'], '[#6&D2&H1]-[#7&D3&H0&+](=[#8&D1&H0])-[#8&D1&H0&-]', 'O=[N+]([O-])[CH]', 0.4),
    Substitution(['OCONH2'], '[#8&D2&H0]-[#6&D3&H0](=[#8&D1&H0])-[#7&D1&H2]', 'NC(=O)[O]', 0.4),
    Substitution(['OCOPh'], '[#8&D2&H0]-[#6&D3&H0](=[#8&D1&H0])-[#6&D3&H0]1:[#6&D2&H1]:[#6&D2&H1]:[#6&D2&H1]:[#6&D2&H1]:[#6&D2&H1]:1', 'O=C(c1ccccc1)[O]', 0.4),
    Substitution(['OCOC6H5'], '[#8&D2&H0]-[#6&D3&H0](=[#8&D1&H0])-[#6&D3&H0]1:[#6&D2&H1]:[#6&D2&H1]:[#6&D2&H1]:[#6&D2&H1]:[#6&D2&H1]:1', 'O=C(c1ccccc1)[O]', 0.4),
    Substitution(['Troc'], '[#6&D4&H0](-[#6&D2&H2]-[#8&D2&H0]-[#6&D3&H0]=[#8&D1&H0])(-[#17&D1&H0])(-[#17&D1&H0])-[#17&D1&H0]', 'O=[C]OCC(Cl)(Cl)Cl', 0.4),
    Substitution(['NHCONH2'], '[#7&D2&H1]-[#6&D3&H0](=[#8&D1&H0])-[#7&D1&H2]', 'NC(=O)[NH]', 0.4),
    Substitution(['OPO3H2'], '[#8&D2&H0]-[#15&D4&H0](=[#8&D1&H0])(-[#8&D1&H1])-[#8&D1&H1]', 'O=P(O)(O)[O]', 0.4),
    Substitution(['MeNH'], '[#6&D1&H3]-[#7&D2&H1]', 'C[NH]', 0.4),
    Substitution(['SO3Li'], '[#16&D4&H0](=[#8&D1&H0])(=[#8&D1&H0])-[#8&D2&H0]-[#3&D1&H0]', '[Li][O][S](=O)=O', 0.4),
    Substitution(['CONHCH3'], '[#6&D3&H0](=[#8&D1&H0])-[#7&D2&H1]-[#6&D1&H3]', 'CN[C]=O', 0.4),
    Substitution(['n-C5H11'], '[#6&D1&H3]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]', 'CCCC[CH2]', 0.4),
    Substitution(['n-C3H7'], '[#6&D1&H3]-[#6&D2&H2]-[#6&D2&H2]', 'CC[CH2]', 0.4),
    Substitution(['CONHNH2'], '[#6&D3&H0](=[#8&D1&H0])-[#7&D2&H1]-[#7&D1&H2]', 'NN[C]=O', 0.4),
    Substitution(['t-C4H9'], '[#6&D4&H0](-[#6&D1&H3])(-[#6&D1&H3])-[#6&D1&H3]', 'C[C](C)C', 0.4),
    Substitution(['Bzl'], '[#6&D2&H1]1:[#6&D2&H1]:[#6&D2&H1]:[#6&D2&H1]:[#6&D3&H0](:[#6&D2&H1]:1)-[#6&D2&H2]', 'c1ccc([CH2])cc1', 0.4),
    Substitution(['NHCOCF3'], '[#7&D2&H1]-[#6&D3&H0](=[#8&D1&H0])-[#6&D4&H0](-[#9&D1&H0])(-[#9&D1&H0])-[#9&D1&H0]', 'O=C(C(F)(F)F)[NH]', 0.4),
    Substitution(['H13C6'], '[#6&D1&H3]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]', 'CCCCC[CH2]', 0.4),
    Substitution(['CONHMe'], '[#6&D3&H0](=[#8&D1&H0])-[#7&D2&H1]-[#6&D1&H3]', 'CN[C]=O', 0.4),
    Substitution(['CH2COO-'], '[#6&D2&H2]-[#6&D3&H0](=[#8&D1&H0])-[#8&D1&H0&-]', 'O=C([O-])[CH2]', 0.4),
    Substitution(['CONMe2'], '[#6&D3&H0](=[#8&D1&H0])-[#7&D3&H0](-[#6&D1&H3])-[#6&D1&H3]', 'CN(C)[C]=O', 0.4),
    Substitution(['C(O)OH'], '[#6&D3&H0](=[#8&D1&H0])-[#8&D1&H1]', 'O=[C]O', 0.4),
    Substitution(['OSO3-'], '[#8&D2&H0]-[#16&D4&H0](=[#8&D1&H0])(=[#8&D1&H0])-[#8&D1&H0&-]', 'O=S(=O)([O-])[O]', 0.4),
    Substitution(['MOM'], '[#6&D2&H2]-[#8&D2&H0]-[#6&D1&H3]', 'CO[CH2]', 0.4),
    Substitution(['Ot-Bu'], '[#8&D2&H0]-[#6&D4&H0](-[#6&D1&H3])(-[#6&D1&H3])-[#6&D1&H3]', 'CC(C)(C)[O]', 0.4),
    Substitution(['SNa'], '[#16&D2&H0]-[#11&D1&H0]', '[Na][S]', 0.4),
    Substitution(['PhCH2O'], '[#6&D3&H0]1(:[#6&D2&H1]:[#6&D2&H1]:[#6&D2&H1]:[#6&D2&H1]:[#6&D2&H1]:1)-[#6&D2&H2]-[#8&D2&H0]', 'c1ccc(C[O])cc1', 0.4),
    Substitution(['H2O3PO'], '[#8&D2&H0]-[#15&D4&H0](=[#8&D1&H0])(-[#8&D1&H1])-[#8&D1&H1]', 'O=P(O)(O)[O]', 0.4),
    Substitution(['F3CF2C'], '[#6&D4&H0](-[#9&D1&H0])(-[#9&D1&H0])-[#6&D4&H0](-[#9&D1&H0])(-[#9&D1&H0])-[#9&D1&H0]', 'FC(F)(F)[C](F)F', 0.4),
    Substitution(['O2C'], '[#6&D3&H0](=[#8&D1&H0])-[#8&D1&H0&-]', 'O=[C][O-]', 0.4),
    Substitution(['Bu3Sn'], '[#6&D1&H3]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#50&D4&H0](-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D1&H3])-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D1&H3]', 'CCC[CH2][Sn]([CH2]CCC)[CH2]CCC', 0.4),
    Substitution(['COCONH2'], '[#6&D3&H0](=[#8&D1&H0])-[#6&D3&H0](=[#8&D1&H0])-[#7&D1&H2]', 'NC(=O)[C]=O', 0.4),
    Substitution(['SO2Na'], '[#16&D3&H0](=[#8&D1&H0])-[#8&D2&H0]-[#11&D1&H0]', 'O=[S][O][Na]', 0.4),
    Substitution(['CF3CH2CH2'], '[#6&D4&H0](-[#9&D1&H0])(-[#9&D1&H0])(-[#9&D1&H0])-[#6&D2&H2]-[#6&D2&H2]', 'FC(F)(F)C[CH2]', 0.4),
    Substitution(['HON'], '[#8&D1&H1]-[#7&D2&H0]', 'O[N]', 0.4),
    Substitution(['COCF3'], '[#6&D3&H0](=[#8&D1&H0])-[#6&D4&H0](-[#9&D1&H0])(-[#9&D1&H0])-[#9&D1&H0]', 'O=[C]C(F)(F)F', 0.4),
    Substitution(['COOt-Bu'], '[#6&D3&H0](=[#8&D1&H0])-[#8&D2&H0]-[#6&D4&H0](-[#6&D1&H3])(-[#6&D1&H3])-[#6&D1&H3]', 'CC(C)(C)O[C]=O', 0.4),
    Substitution(['COMe'], '[#6&D3&H0](=[#8&D1&H0])-[#6&D1&H3]', 'C[C]=O', 0.4),
    Substitution(['MeO2SHN'], '[#7&D2&H1]-[#16&D4&H0](=[#8&D1&H0])(=[#8&D1&H0])-[#6&D1&H3]', 'CS(=O)(=O)[NH]', 0.4),
    Substitution(['CO2CH2OCOt-Bu'], '[#6&D3&H0](=[#8&D1&H0])-[#8&D2&H0]-[#6&D2&H2]-[#8&D2&H0]-[#6&D3&H0](=[#8&D1&H0])-[#6&D4&H0](-[#6&D1&H3])(-[#6&D1&H3])-[#6&D1&H3]', 'CC(C)(C)C(=O)OCO[C]=O', 0.4),
    Substitution(['CH2CONH2'], '[#6&D2&H2]-[#6&D3&H0](=[#8&D1&H0])-[#7&D1&H2]', 'NC(=O)[CH2]', 0.4),
    Substitution(['CF2CF2CF3'], '[#6&D4&H0](-[#9&D1&H0])(-[#9&D1&H0])-[#6&D4&H0](-[#9&D1&H0])(-[#9&D1&H0])-[#6&D4&H0](-[#9&D1&H0])(-[#9&D1&H0])-[#9&D1&H0]', 'FC(F)(F)C(F)(F)[C](F)F', 0.4),
    Substitution(['THP'], '[#6&D2&H2]1-[#6&D3&H1]-[#8&D2&H0]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-1', 'C1CC[CH]OC1', 0.4),
    Substitution(['BrCH2'], '[#35&D1&H0]-[#6&D2&H2]', 'Br[CH2]', 0.4),
    Substitution(['ON'], '[#8&D1&H0]=[#7&D2&H0]', 'O=[N]', 0.4),
    Substitution(['CH2C6H5'], '[#6&D2&H2]-[#6&D3&H0]1:[#6&D2&H1]:[#6&D2&H1]:[#6&D2&H1]:[#6&D2&H1]:[#6&D2&H1]:1', 'c1ccc([CH2])cc1', 0.4),
    Substitution(['OSO3'], '[#8&D2&H0]-[#16&D4&H0](=[#8&D1&H0])(=[#8&D1&H0])-[#8&D1&H1]', 'O=S(=O)(O)[O]', 0.4),
    Substitution(['TBDMS'], '[#14&D4&H0](-[#6&D4&H0](-[#6&D1&H3])(-[#6&D1&H3])-[#6&D1&H3])(-[#6&D1&H3])-[#6&D1&H3]', 'CC(C)(C)[Si](C)C', 0.4),
    Substitution(['CH3(CH2)5'], '[#6&D1&H3]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]', 'CCCCC[CH2]', 0.4),
    Substitution(['MO'], '[#6&D1&H3]-[#8&D2&H0]', 'C[O]', 0.4),
    Substitution(['NCN'], '[#7&D1&H0]#[#6&D2&H0]-[#7&D2&H0]', 'N#C[N]', 0.4),
    Substitution(['CONHSO2CH3'], '[#6&D3&H0](=[#8&D1&H0])-[#7&D2&H1]-[#16&D4&H0](=[#8&D1&H0])(=[#8&D1&H0])-[#6&D1&H3]', 'CS(=O)(=O)N[C]=O', 0.4),
    Substitution(['H33C16'], '[#6&D1&H3]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]-[#6&D2&H2]', 'CCCCCCCCCCCCCCC[CH2]', 0.4),
    Substitution(['HOCH2CH2'], '[#8&D1&H1]-[#6&D2&H2]-[#6&D2&H2]', 'OC[CH2]', 0.4),
]

ABBREVIATIONS = {abbrv: sub for sub in SUBSTITUTIONS + DERIVED_SUBSTITUTIONS for abbrv in sub.abbrvs}

VALENCES = {
    "H": [1], "Li": [1], "Be": [2], "B": [3], "C": [4], "N": [3, 5], "O": [2], "F": [1],
    "Na": [1], "Mg": [2], "Al": [3], "Si": [4], "P": [5, 3], "S": [6, 2, 4], "Cl": [1], "K": [1], "Ca": [2],
    "Br": [1], "I": [1]
}

ELEMENTS = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"
]

COLORS = {
    u'c': '0.0,0.75,0.75', u'b': '0.0,0.0,1.0', u'g': '0.0,0.5,0.0', u'y': '0.75,0.75,0',
    u'k': '0.0,0.0,0.0', u'r': '1.0,0.0,0.0', u'm': '0.75,0,0.75'
}

# tokens of condensed formula
FORMULA_REGEX = re.compile(
    r'(?:' + '|'.join([re.escape(k) for sub in SUBSTITUTIONS for k in sub.abbrvs]) + r'|R[0-9]*|[A-Z][a-z]+|[A-Z]|[0-9]+|\(|\))')
