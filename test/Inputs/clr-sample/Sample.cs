using System;
using System.Text;

namespace KraftwerkTest
{
    public class Sample
    {
        public static int Add(int a, int b)
        {
            return a + b;
        }

        public static int SumTo(int n)
        {
            int total = 0;
            for (int i = 1; i <= n; i++)
            {
                total += i;
            }
            return total;
        }

        public static int SwitchDay(int x)
        {
            switch (x)
            {
                case 0: return 10;
                case 1: return 20;
                case 2: return 30;
                default: return -1;
            }
        }

        public static int TryCatchExample(int a, int b)
        {
            try
            {
                return a / b;
            }
            catch (DivideByZeroException)
            {
                return -1;
            }
        }

        // Obfuscation test: XOR string decryptor + proxy forwarder
        private static string DecryptString(string encoded, int key)
        {
            char[] chars = encoded.ToCharArray();
            for (int i = 0; i < chars.Length; i++)
            {
                chars[i] = (char)(chars[i] ^ key);
            }
            return new string(chars);
        }

        private static string ProxyDecrypt(string encoded, int key)
        {
            return DecryptString(encoded, key);
        }

        public static string GetSecret()
        {
            // "Kraftwerk" XOR 0x05 = "Nwdcqrbwn" -> wait: let's compute exact XOR 1:
            // 'H'^1='I', 'e'^1='d', 'l'^1='m', 'l'^1='m', 'o'^1='n' -> "Idmmn"
            return ProxyDecrypt("Idmmn", 1);
        }
    }
}
